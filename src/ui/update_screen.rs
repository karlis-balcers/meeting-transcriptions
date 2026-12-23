use super::*;
use crate::updates::{self, Download, Staged, Update};

#[derive(Default)]
pub(super) enum Status {
    #[default]
    Idle,
    Checking,
    Current,
    Available(Update),
    Downloading(Download),
    Ready(Staged),
    Installing,
    Installed,
    Failed(String),
}

impl Status {
    pub(super) fn poll(&mut self) {
        if let Self::Downloading(download) = self
            && let Some(result) = download.poll()
        {
            *self = match result {
                Ok(stage) => Self::Ready(stage),
                Err(e) => Self::Failed(e.to_string()),
            };
        }
    }

    pub(super) fn busy(&self) -> bool {
        matches!(self, Self::Checking | Self::Downloading(_))
    }
}

impl App {
    fn update_task(
        &mut self,
        status: Status,
        run: impl FnOnce() -> Result<Status> + Send + 'static,
    ) {
        self.update = status;
        let tx = self.background.0.clone();
        thread::spawn(move || {
            let result = run().unwrap_or_else(|e| Status::Failed(e.to_string()));
            let _ = tx.send(Background::Update(result));
        });
    }

    pub(super) fn check_updates(&mut self) {
        self.update_task(Status::Checking, || {
            Ok(updates::check()?.map_or(Status::Current, Status::Available))
        });
    }

    pub(super) fn update_notice(&mut self, ui: &mut Ui) {
        let label = match &self.update {
            Status::Available(u) => format!("Update available  ·  v{}  ›", u.version),
            Status::Downloading(d) if d.percent < 100 => {
                format!("Downloading update  ·  {}%", d.percent)
            }
            Status::Downloading(_) => "Preparing update…".into(),
            Status::Ready(_) => "Update ready to install  ›".into(),
            _ => return,
        };
        ui.horizontal(|ui| {
            if ui.button(RichText::new(label).color(MINT)).clicked() {
                self.updates_open = true;
            }
            if matches!(self.update, Status::Available(_)) && ui.button("Later").clicked() {
                self.update = Status::Idle;
            }
        });
    }

    pub(super) fn can_install(&self) -> bool {
        self.commands.is_none()
            && self.pending.is_none()
            && self.saving.is_empty()
            && !self.loading
            && self.downloading.is_none()
            && !self.view.waiting()
            && self.shutdown == Shutdown::Idle
    }

    pub(super) fn update_screen(&mut self, ui: &mut Ui) {
        ui.colored_label(MUTED, format!("Installed  ·  v{}", updates::CURRENT));
        match &self.update {
            Status::Idle | Status::Current | Status::Failed(_) => {
                if let Status::Failed(message) = &self.update {
                    ui.colored_label(GOLD, message);
                } else if matches!(self.update, Status::Current) {
                    ui.colored_label(MINT, "You're up to date.");
                }
                if ui.button("Check GitHub for updates").clicked() {
                    self.check_updates();
                }
                ui.colored_label(MUTED, "Change startup checks in Settings.");
            }
            Status::Checking => {
                ui.label("Checking GitHub…");
            }
            Status::Available(u) => {
                ui.colored_label(
                    MINT,
                    format!("v{} available  ·  {} MB", u.version, u.megabytes()),
                );
                if !updates::packaged() {
                    ui.label("Only packaged apps can update in place. Download the ZIP from GitHub Releases.");
                } else if ui.button("Download update").clicked()
                    && let Status::Available(u) = std::mem::take(&mut self.update)
                {
                    self.update = Status::Downloading(u.download());
                } else {
                    ui.colored_label(MUTED, "You choose when to restart and install.");
                }
            }
            Status::Downloading(download) => {
                let p = download.percent;
                if p < 100 {
                    ui.add(
                        egui::ProgressBar::new(p as f32 / 100.)
                            .text(format!("Downloading  ·  {p}%")),
                    );
                    if ui.button("Cancel download").clicked() {
                        self.update = Status::Idle;
                    }
                } else {
                    ui.label("Verifying and unpacking…");
                }
            }
            Status::Ready(stage) => {
                ui.colored_label(MINT, format!("v{} verified", stage.version));
                let enabled = self.can_install();
                if ui
                    .add_enabled(enabled, primary("Restart and install", ACCENT))
                    .clicked()
                    && let Status::Ready(stage) = std::mem::take(&mut self.update)
                {
                    // Release memory-mapped models before replacing Windows files.
                    let local = self.local.take();
                    self.update_task(Status::Installing, move || {
                        drop(local);
                        stage.install()?;
                        Ok(Status::Installed)
                    });
                }
                ui.colored_label(
                    MUTED,
                    if enabled {
                        "A backup of the current app will be kept in the install folder."
                    } else {
                        "Finish recording and wait for pending work before restarting."
                    },
                );
            }
            Status::Installing | Status::Installed => {
                ui.label("Installing and restarting…");
            }
        }
    }
}
