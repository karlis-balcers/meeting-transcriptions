use crate::{
    audio::{self, Devices, Input},
    insights, preferences,
    questions::{Question, Reply},
    recording::{self, Event},
    settings::{self, Settings},
    speech::{self, Speech},
    store::{self, Line, Speakers, Stats},
};
use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, unbounded};
use eframe::egui::{
    self, Align, Align2, Button, Color32, Context, FontId, Frame, Layout, Margin, RichText, Sense,
    Stroke, Ui, Vec2, ViewportCommand, vec2,
};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

const BG: Color32 = Color32::from_rgb(19, 22, 29);
const PANEL: Color32 = Color32::from_rgb(27, 31, 40);
const BORDER: Color32 = Color32::from_rgb(51, 57, 70);
const TEXT: Color32 = Color32::from_rgb(234, 239, 249);
pub const MUTED: Color32 = Color32::from_rgb(157, 168, 187);
pub const ACCENT: Color32 = Color32::from_rgb(118, 206, 250);
const MINT: Color32 = Color32::from_rgb(104, 221, 185);
const RED: Color32 = Color32::from_rgb(255, 117, 136);
const GOLD: Color32 = Color32::from_rgb(255, 205, 121);
const COLORS: [Color32; 5] = [
    MINT,
    GOLD,
    Color32::from_rgb(165, 178, 255),
    RED,
    Color32::LIGHT_GREEN,
];

pub fn launch(demo: bool, screenshot: Option<PathBuf>) -> Result<()> {
    // The installer looks for this and waits until the app is closed. Windows
    // releases it when the process ends.
    #[cfg(windows)]
    // SAFETY: The name is a static string, and there are no security attributes.
    unsafe {
        use windows::{Win32::System::Threading::CreateMutexW, core::w};
        CreateMutexW(None, false, w!("MeetingTranscriptions"))?;
    }
    let mut viewport = egui::ViewportBuilder::default()
        .with_inner_size([460., 440.])
        .with_min_inner_size([340., 210.]);
    if let Ok(icon) = eframe::icon_data::from_png_bytes(include_bytes!("../packaging/icon.png")) {
        viewport = viewport.with_icon(icon);
    }
    let opts = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "Meeting Transcriptions",
        opts,
        Box::new(move |cc| {
            configure(&cc.egui_ctx);
            Ok(Box::new(App::new(demo, screenshot)))
        }),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

fn configure(ctx: &Context) {
    ctx.set_theme(egui::Theme::Dark);
    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::dark();
    let v = &mut style.visuals;
    v.panel_fill = BG;
    v.window_fill = PANEL;
    v.override_text_color = Some(TEXT);
    v.extreme_bg_color = PANEL;
    v.selection.bg_fill = Color32::from_rgb(31, 83, 106);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1_f32, BORDER);
    v.widgets.inactive.weak_bg_fill = Color32::from_rgb(37, 45, 61);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(51, 64, 84);
    v.widgets.hovered.bg_stroke = Stroke::new(1_f32, ACCENT);
    for w in [
        &mut v.widgets.inactive,
        &mut v.widgets.hovered,
        &mut v.widgets.active,
        &mut v.widgets.open,
    ] {
        w.corner_radius = 7.into();
    }
    style.spacing.item_spacing = vec2(10., 8.);
    style.spacing.button_padding = vec2(10., 6.);
    style.spacing.interact_size.y = 30.;
    style
        .text_styles
        .insert(egui::TextStyle::Body, FontId::proportional(15.));
    style
        .text_styles
        .insert(egui::TextStyle::Button, FontId::proportional(14.5));
    ctx.set_style_of(egui::Theme::Dark, style);
}

enum Background {
    Update(update_screen::Status),
    Devices(Result<Devices>),
    Progress(speech::LocalModel, u64),
    Downloaded(speech::LocalModel, Result<()>),
    Model(speech::LocalModel, Result<Speech>),
    Profiles(Result<Speakers>),
    Answer(u64, usize, Result<String>),
}
#[derive(Default, Debug, PartialEq, Eq, Clone, Copy, Hash)]
enum Tab {
    #[default]
    Transcript,
    Questions,
    Details,
}

#[derive(Default)]
struct View {
    id: u64,
    title: String,
    start: Option<Instant>,
    duration: u64,
    levels: [f32; 2],
    routes: [audio::Route; 2],
    transcribing: bool,
    drafts: [Option<(String, String)>; 2],
    path: Option<PathBuf>,
    lines: Vec<Line>,
    heights: HashMap<usize, (usize, bool, f32)>,
    width: f32,
    // First visible turn and its position relative to the top when reading back.
    scroll_anchor: Option<(usize, f32)>,
    locate: Option<usize>,
    scroll_questions: bool,
    stats: Option<Stats>,
    colors: HashMap<String, Color32>,
    questions: Vec<Question>,
    input: String,
    focus_input: bool,
    tab: Tab,
    selected: String,
    rename: String,
    muted: bool,
    failed: bool,
    demo: bool,
}
impl View {
    fn color(&self, name: &str) -> Color32 {
        self.colors.get(name).copied().unwrap_or(MINT)
    }

    fn line(&mut self, line: Line) {
        self.stats = None;
        if let Some(existing) = self.lines.iter_mut().rev().find(|l| l.id == line.id) {
            // A note on any fragment can change the height of its whole group.
            self.heights.clear();
            *existing = line;
            return;
        }
        let count = self.colors.values().filter(|&&c| c != ACCENT).count();
        self.colors.entry(line.name.clone()).or_insert(if line.me {
            ACCENT
        } else {
            COLORS[count % COLORS.len()]
        });
        let position = self.lines.partition_point(|l| l.at <= line.at);
        if line.questions() > 0 {
            self.questions
                .push(Question::detected(&line, &self.lines[..position]));
        }
        self.lines.insert(position, line);
    }

    fn manual_pending(&self) -> bool {
        self.questions
            .iter()
            .rev()
            .find(|q| q.line.is_none())
            .is_some_and(|q| matches!(q.reply, Reply::Waiting))
    }

    fn waiting(&self) -> bool {
        self.questions
            .iter()
            .any(|q| matches!(q.reply, Reply::Waiting))
    }

    fn select(&mut self, name: &str) {
        self.selected = name.to_owned();
        self.rename = name.to_owned();
    }
}

#[derive(Default, PartialEq, Eq)]
enum Shutdown {
    #[default]
    Idle,
    Confirm,
    Finish,
    Quit,
}

// Dropping this cancels the download at its next progress update.
struct ModelDownload {
    model: speech::LocalModel,
    percent: u64,
    _active: Arc<()>,
}

struct App {
    settings: Settings,
    update: update_screen::Status,
    updates_open: bool,
    draft: Option<Settings>,
    providers: preferences::Providers,
    audio_open: bool,
    config_error: bool,
    devices: Devices,
    scanning: bool,
    local: Option<Speech>,
    loading: bool,
    downloading: Option<ModelDownload>,
    auto: bool,
    minimize: bool,
    moving_window: bool,
    commands: Option<Sender<Input>>,
    events: (Sender<Event>, Receiver<Event>),
    background: (Sender<Background>, Receiver<Background>),
    view: View,
    counter: u64,
    pending: Option<u64>,
    saving: HashSet<u64>,
    shutdown: Shutdown,
    error: String,
    profiles: Option<Speakers>,
    delete: String,
    avatars: HashMap<String, Option<egui::TextureHandle>>,
    demo_dir: Option<tempfile::TempDir>,
    screenshot: Option<PathBuf>,
}

impl App {
    fn new(demo: bool, screenshot: Option<PathBuf>) -> Self {
        let mut error = String::new();
        let settings = if demo {
            Settings::default()
        } else {
            Settings::load(&settings::home()).unwrap_or_else(|e| {
                error = format!("{e:#}");
                Settings::default()
            })
        };
        let auto = settings.auto_start;
        let mut app = Self {
            settings,
            update: Default::default(),
            updates_open: false,
            auto,
            minimize: false,
            moving_window: false,
            config_error: !error.is_empty(),
            error,
            devices: Devices::default(),
            draft: None,
            providers: Default::default(),
            audio_open: false,
            scanning: false,
            local: None,
            loading: false,
            downloading: None,
            commands: None,
            events: unbounded(),
            background: unbounded(),
            view: View::default(),
            counter: 0,
            pending: None,
            saving: HashSet::new(),
            shutdown: Shutdown::Idle,
            profiles: None,
            delete: String::new(),
            avatars: HashMap::new(),
            demo_dir: None,
            screenshot,
        };
        if demo {
            app.start(true);
        } else {
            app.rescan();
            app.load();
            if !app.config_error
                && app.settings.check_for_updates
                && crate::updates::packaged()
                && crate::updates::startup(&settings::home())
            {
                app.check_updates();
            }
        }
        app
    }
    fn rescan(&mut self) {
        self.scanning = true;
        let tx = self.background.0.clone();
        thread::spawn(move || {
            let _ = tx.send(Background::Devices(audio::devices()));
        });
    }
    fn load(&mut self) {
        let Some(model) = self.settings.local_model() else {
            return;
        };
        if self.loading || self.local.is_some() {
            return;
        }
        let Some(path) = model.find() else {
            return;
        };
        self.loading = true;
        let tx = self.background.0.clone();
        thread::spawn(move || {
            let path = model.keep(path, &model.cached());
            let _ = tx.send(Background::Model(model, model.load(&path)));
        });
    }
    // Only ever called from a button. The app never downloads a model by itself.
    fn download(&mut self, model: speech::LocalModel) {
        if self.downloading.is_some() {
            return;
        }
        self.error.clear();
        let active = Arc::new(());
        let wanted = Arc::downgrade(&active);
        self.downloading = Some(ModelDownload {
            model,
            percent: 0,
            _active: active,
        });
        let tx = self.background.0.clone();
        thread::spawn(move || {
            let mut last = 0;
            let result = model.download(&model.cached(), |percent| {
                anyhow::ensure!(wanted.strong_count() > 0, "Download cancelled");
                if percent != last {
                    let _ = tx.send(Background::Progress(model, percent));
                    last = percent;
                }
                Ok(())
            });
            if wanted.strong_count() > 0 {
                let _ = tx.send(Background::Downloaded(model, result));
            }
        });
    }
    fn open_profiles(&mut self) {
        let dir = self.settings.output_dir.clone();
        let tx = self.background.0.clone();
        self.profiles = Some(Speakers::new());
        thread::spawn(move || {
            let _ = tx.send(Background::Profiles(store::profiles(Path::new(&dir))));
        });
    }
    fn save(&mut self, s: &Settings) -> bool {
        if self.config_error {
            self.error =
                "Repair settings-rust.json before saving. Your file was left intact.".into();
            return false;
        }
        if let Err(e) = speech::Filter::new(s).and_then(|_| s.save()) {
            self.error = format!("{e:#}");
            return false;
        }
        true
    }
    fn save_keys(&mut self, s: &Settings) -> bool {
        let result = s.validate().and_then(|_| self.providers.save_keys(s));
        if let Err(e) = &result {
            self.error = format!("{e:#}");
        }
        result.is_ok()
    }
    fn start(&mut self, demo: bool) {
        self.audio_open = false;
        self.auto = false;
        self.error.clear();
        let mut s = self.settings.clone();
        if demo {
            match tempfile::tempdir() {
                Ok(dir) => {
                    s = Settings {
                        output_dir: dir.path().to_string_lossy().into(),
                        ..Default::default()
                    };
                    self.demo_dir = Some(dir);
                }
                Err(e) => {
                    self.error = e.to_string();
                    return;
                }
            }
        }
        self.counter += 1;
        self.view = View {
            id: self.counter,
            demo,
            ..Default::default()
        };
        self.pending = Some(self.counter);
        self.commands = Some(recording::start(
            self.counter,
            s,
            self.local.clone(),
            demo,
            self.events.0.clone(),
        ));
    }
    fn send(&self, cmd: Input) {
        if let Some(tx) = &self.commands {
            let _ = tx.send(cmd);
        }
    }
    fn stop(&mut self) {
        self.send(Input::Stop);
        self.commands = None;
        self.saving.insert(self.view.id);
        self.pending = None;
        self.view.levels = [0.; 2];
        self.view.start = None;
    }

    #[cfg(any(windows, test))]
    fn prepare_window(&mut self, input: &mut egui::RawInput, moving: bool) {
        self.moving_window = moving
            && self.view.path.is_some()
            && self.shutdown == Shutdown::Idle
            && !input.viewport().close_requested()
            && input.viewport().minimized != Some(true);
        if self.moving_window {
            // Windows can repaint synchronously on every resize. Keep egui's
            // previous layout size while the native window follows the pointer.
            input.screen_rect = None;
        }
    }

    fn process(&mut self) {
        self.update.poll();
        while let Ok(event) = self.background.1.try_recv() {
            match event {
                Background::Update(status) => {
                    if matches!(self.update, update_screen::Status::Installing)
                        && matches!(status, update_screen::Status::Failed(_))
                    {
                        self.load();
                    }
                    self.update = status;
                }
                Background::Devices(r) => {
                    self.scanning = false;
                    match r {
                        Ok(d) => self.devices = d,
                        Err(e) => self.error = format!("Device scan failed. {e:#}"),
                    }
                }
                Background::Progress(model, percent) => {
                    if let Some(download) = &mut self.downloading
                        && download.model == model
                    {
                        download.percent = percent;
                    }
                }
                Background::Downloaded(model, r) => {
                    self.downloading = None;
                    self.providers.recheck_model();
                    match r {
                        Ok(()) => self.load(),
                        Err(e) => self.error = format!("{} was not downloaded. {e:#}", model.name),
                    }
                }
                Background::Model(model, r) => {
                    self.loading = false;
                    // Settings may have changed during the hash check.
                    if self.settings.local_model() != Some(model) {
                        self.load();
                        continue;
                    }
                    match r {
                        Ok(s) => self.local = Some(s),
                        Err(e) => {
                            self.error = format!("Model setup failed. {e:#}");
                            self.auto = false;
                        }
                    }
                }
                Background::Answer(id, idx, result) => {
                    if id == self.view.id
                        && let Some(q) = self.view.questions.get_mut(idx)
                    {
                        q.reply = Reply::from_result(result);
                    }
                }
                Background::Profiles(r) => match r {
                    Ok(book) if self.profiles.is_some() => self.profiles = Some(book),
                    Err(e) => self.error = format!("{e:#}"),
                    _ => {}
                },
            }
        }
        while let Ok(event) = self.events.1.try_recv() {
            let view = &mut self.view;
            match event {
                Event::Started(id, path) if self.pending == Some(id) => {
                    if view.id != id {
                        self.saving.insert(view.id);
                    } else if !view.demo && self.settings.minimize_on_record {
                        self.minimize = true;
                    }
                    *view = View {
                        id,
                        start: Some(Instant::now()),
                        path: Some(path),
                        muted: view.muted,
                        demo: view.demo,
                        ..View::default()
                    };
                    self.pending = None;
                }
                Event::Routes(id, routes) if view.id == id && self.commands.is_some() => {
                    view.routes = routes;
                }
                Event::Levels(id, levels, title) if view.id == id && self.commands.is_some() => {
                    view.levels = levels;
                    view.title = title;
                }
                Event::Transcribing(id, busy) if view.id == id => view.transcribing = busy,
                Event::Draft(id, src, draft) if view.id == id => view.drafts[src] = draft,
                Event::Line(id, line) if view.id == id => view.line(line),
                Event::Rename(id, old, name) if view.id == id => {
                    for l in &mut view.lines {
                        if l.name == old {
                            l.name.clone_from(&name);
                        }
                    }
                    for (speaker, _) in view.drafts.iter_mut().flatten() {
                        if *speaker == old {
                            speaker.clone_from(&name);
                        }
                    }
                    if let Some(color) = view.colors.remove(&old) {
                        view.colors.entry(name.clone()).or_insert(color);
                    }
                    if view.selected == old {
                        view.select(&name);
                    }
                    view.stats = None;
                    view.heights.clear();
                }
                Event::Answer(id, line, result) if view.id == id => {
                    if let Some(q) = view.questions.iter_mut().find(|q| q.line == Some(line)) {
                        view.heights.clear();
                        q.reply = result.map_or(Reply::Waiting, Reply::from_result);
                    }
                }
                Event::Warning(id, msg) => {
                    self.error = if id == view.id {
                        msg
                    } else {
                        format!("Previous meeting · {msg}")
                    }
                }
                Event::Stopped(id) => {
                    self.saving.insert(id);
                    if id == view.id {
                        self.commands = None;
                        self.pending = None;
                        view.start = None;
                        view.levels = [0.; 2];
                    }
                }
                Event::Done(id, r) => {
                    self.saving.remove(&id);
                    if self.pending == Some(id) {
                        self.pending = None;
                    }
                    if id == view.id {
                        view.drafts = Default::default();
                        self.commands = None;
                        self.pending = None;
                        view.start = None;
                        view.levels = [0.; 2];
                    }
                    if let Err(e) = r {
                        self.error = format!("{e:#}");
                        if id == view.id {
                            view.failed = true;
                        }
                    }
                    if self.profiles.is_some() {
                        self.open_profiles();
                    }
                }
                _ => {}
            }
        }
        if let Some(start) = self.view.start {
            self.view.duration = start.elapsed().as_secs();
        }
    }
    fn ready(&self) -> bool {
        (!self.settings.local() || self.local.is_some())
            && (self.settings.mic || self.settings.system)
    }

    fn ask(&mut self) {
        let v = &mut self.view;
        let text = v.input.trim();
        if text.is_empty() || v.manual_pending() {
            return;
        }
        let enabled = self.settings.answer_enabled && !v.demo;
        let q = Question::typed(text.to_owned(), &v.lines, enabled);
        if enabled {
            let tx = self.background.0.clone();
            let s = self.settings.clone();
            let context = q.transcript_context(&v.lines, s.llm_context_lines);
            let question = q.text.clone();
            let id = v.id;
            let index = v.questions.len();
            thread::spawn(move || {
                let _ = tx.send(Background::Answer(
                    id,
                    index,
                    insights::answer(&s, &question, &context, true),
                ));
            });
        }
        v.questions.push(q);
        v.input.clear();
        v.scroll_questions = true;
        v.focus_input = true;
        v.tab = Tab::Questions;
    }
}

mod components;
pub use components::download_progress;
mod screens;
mod update_screen;

impl eframe::App for App {
    #[cfg(windows)]
    fn raw_input_hook(&mut self, _: &Context, input: &mut egui::RawInput) {
        use windows::Win32::{
            System::Threading::GetCurrentThreadId,
            UI::WindowsAndMessaging::{GUI_INMOVESIZE, GUITHREADINFO, GetGUIThreadInfo},
        };
        let mut info = GUITHREADINFO {
            cbSize: size_of::<GUITHREADINFO>() as u32,
            ..Default::default()
        };
        // SAFETY: query only our UI thread with a correctly sized writable buffer.
        let ok = unsafe { GetGUIThreadInfo(GetCurrentThreadId(), &mut info) }.is_ok();
        self.prepare_window(input, ok && info.flags.contains(GUI_INMOVESIZE));
    }

    fn clear_color(&self, _: &egui::Visuals) -> [f32; 4] {
        BG.to_normalized_gamma_f32()
    }

    fn update(&mut self, ctx: &Context, _: &mut eframe::Frame) {
        if self.moving_window {
            // Only defer consuming UI events. Capture, recognition and saving
            // continue on their workers. Recheck even if no final resize arrives.
            self.draw(ctx);
            ctx.request_repaint_after(Duration::from_millis(80));
            return;
        }
        let quiet = self.error.is_empty();
        self.process();
        // Point out lost speech or a failed save while another window is in front.
        if quiet
            && !self.error.is_empty()
            && self.view.path.is_some()
            && ctx.input(|i| i.viewport().focused == Some(false))
        {
            ctx.send_viewport_cmd(ViewportCommand::RequestUserAttention(
                egui::UserAttentionType::Informational,
            ));
        }
        if matches!(self.update, update_screen::Status::Installed) {
            self.quit(ctx);
            return;
        }
        let close_requested = ctx.input(|i| i.viewport().close_requested());
        if matches!(self.update, update_screen::Status::Installing) {
            if close_requested {
                ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            }
            self.draw(ctx);
            ctx.request_repaint_after(Duration::from_millis(100));
            return;
        }
        if close_requested {
            if self.shutdown == Shutdown::Quit {
                return;
            }
            if self.shutdown == Shutdown::Idle {
                if self.commands.is_none() && self.saving.is_empty() {
                    return;
                }
                self.shutdown = Shutdown::Confirm;
            }
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
        }
        if self.shutdown == Shutdown::Finish && self.pending.is_none() {
            if self.commands.is_some() {
                self.stop();
            }
            if self.saving.is_empty() {
                if self.error.is_empty() {
                    self.quit(ctx);
                } else {
                    self.shutdown = Shutdown::Idle;
                }
            }
        }
        if self.shutdown == Shutdown::Quit {
            return;
        }
        if self.shutdown == Shutdown::Idle
            && self.auto
            && self.commands.is_none()
            && self.draft.is_none()
            && !self.updates_open
            && !self.audio_open
            && self.profiles.is_none()
            && (!self.settings.local() || self.local.is_some())
        {
            self.start(false);
        }
        if std::mem::take(&mut self.minimize)
            && self.commands.is_some()
            && self.error.is_empty()
            && self.shutdown == Shutdown::Idle
        {
            ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
        }
        self.draw(ctx);
        if self.shutdown == Shutdown::Confirm {
            self.confirm_quit(ctx);
        }
        if self.screenshot.is_some() && self.view.lines.len() >= 4 {
            ctx.send_viewport_cmd(ViewportCommand::Screenshot(Default::default()));
            if let Some(image) = ctx.input(|i| {
                i.events.iter().find_map(|e| {
                    if let egui::Event::Screenshot { image, .. } = e {
                        Some(image.clone())
                    } else {
                        None
                    }
                })
            }) {
                let bytes = image
                    .pixels
                    .iter()
                    .flat_map(|p| p.to_array())
                    .collect::<Vec<_>>();
                let path = self.screenshot.take().unwrap();
                if let Err(e) = image::save_buffer(
                    path,
                    &bytes,
                    image.width() as u32,
                    image.height() as u32,
                    image::ColorType::Rgba8,
                ) {
                    eprintln!("{e}");
                }
                self.shutdown = Shutdown::Finish;
            }
        }
        if self.commands.is_some()
            || !self.saving.is_empty()
            || self.loading
            || self.shutdown == Shutdown::Finish
        {
            let interval = if ctx.input(|i| i.viewport().minimized == Some(true)) {
                1000
            } else if self.view.tab == Tab::Details
                || self.shutdown == Shutdown::Finish
                || self.loading
            {
                80
            } else {
                200
            };
            ctx.request_repaint_after(Duration::from_millis(interval));
        } else if self.scanning
            || self.downloading.is_some()
            || self.profiles.is_some()
            || self.view.waiting()
            || self.update.busy()
        {
            ctx.request_repaint_after(Duration::from_millis(160));
        }
    }
}
fn open_dir(path: &Path) -> Result<()> {
    std::fs::create_dir_all(path)?;
    let cmd = if cfg!(windows) {
        "explorer.exe"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    std::process::Command::new(cmd)
        .arg(path.canonicalize()?)
        .spawn()?;
    Ok(())
}
fn avatar_path(name: &str) -> PathBuf {
    use sha2::{Digest, Sha256};
    settings::home().join("avatars").join(format!(
        "{:x}.png",
        Sha256::digest(name.trim().to_lowercase())
    ))
}
fn save_picture(name: &str, path: &Path) -> Result<()> {
    let image = image::open(path)?.resize_to_fill(160, 160, image::imageops::FilterType::Lanczos3);
    let mut bytes = std::io::Cursor::new(Vec::new());
    image.write_to(&mut bytes, image::ImageFormat::Png)?;
    settings::write_atomic(&avatar_path(name), &bytes.into_inner())
}
fn avatar(ctx: &Context, name: &str) -> Option<egui::TextureHandle> {
    let image = image::open(avatar_path(name)).ok()?.to_rgba8();
    let data = egui::ColorImage::from_rgba_unmultiplied(
        [image.width() as usize, image.height() as usize],
        image.as_raw(),
    );
    Some(ctx.load_texture(name, data, Default::default()))
}
fn primary(text: &str, color: Color32) -> Button<'_> {
    Button::new(RichText::new(text).size(15.).strong().color(BG))
        .min_size(vec2(82., 37.))
        .fill(color)
}
fn heading(text: &str) -> RichText {
    RichText::new(text).size(17.).strong()
}
fn clock(sec: u64) -> String {
    if sec < 3600 {
        format!("{:02}:{:02}", sec / 60, sec % 60)
    } else {
        format!("{}:{:02}:{:02}", sec / 3600, (sec / 60) % 60, sec % 60)
    }
}
fn waveform(ui: &mut Ui, size: f32, color: Color32) {
    let (r, _) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    for (i, h) in [0.2, 0.5, 0.88, 0.38, 0.65, 0.29, 0.15].iter().enumerate() {
        let c = r.center() + vec2((i as f32 - 3.) * size / 7., 0.);
        ui.painter().rect_filled(
            egui::Rect::from_center_size(c, vec2(size / 12., size * h)),
            4,
            color,
        );
    }
}
fn meter(ui: &mut Ui, level: f32, threshold: f32, color: Color32) {
    let (r, hit) = ui.allocate_exact_size(vec2(ui.available_width(), 6.), Sense::hover());
    let width = |rms: f32| r.width() * (rms.ln_1p() / 32768_f32.ln_1p()).clamp(0., 1.);
    let rms = level * 32768.;
    ui.painter().rect_filled(r, 3, BORDER);
    ui.painter().rect_filled(
        egui::Rect::from_min_size(r.min, vec2(width(rms), r.height())),
        3,
        color,
    );
    ui.painter().vline(
        r.left() + width(threshold),
        r.expand(2.).y_range(),
        Stroke::new(1.5_f32, TEXT),
    );
    hit.on_hover_text(format!(
        "Peak RMS {rms:.0}  ·  Noise threshold {threshold:.0}"
    ));
}

fn choose_picture() -> Option<PathBuf> {
    rfd::FileDialog::new()
        .add_filter("Picture", &["png", "jpg", "jpeg"])
        .pick_file()
}
fn profile_numbers(ui: &mut Ui, name: &str, s: &store::Speaker) {
    ui.label(heading(name));
    ui.label(format!(
        "{} meetings  ·  {:.1} min  ·  {:.0}% average share  ·  {:.0} wpm",
        s.meetings,
        s.talk_seconds / 60.,
        s.talk_share * 100.,
        s.wpm
    ));
    ui.label(format!(
        "{} questions  ·  {} interruptions  ·  {} filler words",
        s.questions, s.interruptions, s.fillers
    ));
    ui.colored_label(MUTED, s.top_topics.join("  ·  "));
}
#[cfg(test)]
mod tests;
