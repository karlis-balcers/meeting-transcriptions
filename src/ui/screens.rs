use super::{components::*, *};
use egui::{Key, ScrollArea};

impl App {
    pub(super) fn quit(&mut self, ctx: &Context) {
        self.shutdown = Shutdown::Quit;
        ctx.send_viewport_cmd(ViewportCommand::Close);
    }

    pub(super) fn confirm_quit(&mut self, ctx: &Context) {
        let dialog = egui::Modal::new(egui::Id::new("confirm quit")).show(ctx, |ui| {
            ui.set_max_width(300.);
            ui.heading("Quit Meeting Transcriptions?");
            ui.label("Finish and quit stops recording and saves the remaining transcription.");
            ui.label(
                "Quit now discards unfinished transcription. Saved text stays in your transcript.",
            );
            ui.add_space(8.);
            ui.horizontal_wrapped(|ui| {
                if ui.button("Keep open").clicked() {
                    self.shutdown = Shutdown::Idle;
                }
                if ui.button("Finish and quit").clicked() {
                    self.shutdown = Shutdown::Finish;
                    ctx.request_repaint();
                }
                if ui.button("Quit now").clicked() {
                    self.quit(ctx);
                }
            });
        });
        if self.shutdown == Shutdown::Confirm && dialog.should_close() {
            self.shutdown = Shutdown::Idle;
        }
    }

    pub(super) fn draw(&mut self, ctx: &Context) {
        if ctx.input(|i| i.viewport().minimized == Some(true)) && self.shutdown == Shutdown::Idle {
            return;
        }
        let options =
            self.draft.is_some() || self.profiles.is_some() || self.audio_open || self.updates_open;
        let meeting = self.view.path.is_some();
        let recording = self.commands.is_some();
        let installing = matches!(self.update, update_screen::Status::Installing);
        if options
            && !installing
            && self.shutdown == Shutdown::Idle
            && ctx.input(|i| i.key_pressed(Key::Escape))
        {
            self.close_options();
            ctx.request_repaint();
            return;
        }
        if !options && self.shutdown == Shutdown::Idle && meeting {
            if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::K)) {
                self.view.tab = Tab::Questions;
                self.view.focus_input = true;
            }
            if ctx.input(|i| i.key_pressed(Key::Escape)) {
                self.view.tab = Tab::Transcript;
            }
            if recording
                && self.pending.is_none()
                && !ctx.wants_keyboard_input()
                && ctx.input(|i| i.modifiers.is_none() && i.key_pressed(Key::S))
            {
                self.send(Input::Split);
            }
        }
        if !self.error.is_empty() || self.shutdown == Shutdown::Finish {
            egui::TopBottomPanel::bottom("status")
                .frame(Frame::new().fill(PANEL).inner_margin(10))
                .show(ctx, |ui| {
                    if self.shutdown == Shutdown::Finish {
                        ui.horizontal(|ui| {
                            if ui.button("Keep open").clicked() {
                                self.shutdown = Shutdown::Idle;
                            }
                            if ui.button("Quit now").clicked() {
                                self.quit(ctx);
                            }
                            ui.label("Finishing before closing…");
                        });
                    } else {
                        ui.horizontal_top(|ui| {
                            if ui.small_button("Dismiss").clicked() {
                                self.error.clear();
                            }
                            // A label in a horizontal layout would not wrap.
                            ui.vertical(|ui| {
                                ScrollArea::vertical().max_height(52.).show(ui, |ui| {
                                    ui.colored_label(RED, &self.error);
                                });
                            });
                        });
                    }
                });
        }
        let pad = ((ctx.content_rect().width() - 740.) / 2.).clamp(16., 127.) as i8;
        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(BG)
                    .inner_margin(Margin::symmetric(pad, 10)),
            )
            .show(ctx, |ui| {
                if self.shutdown != Shutdown::Idle || installing {
                    ui.disable();
                }
                if options {
                    self.options(ui);
                    return;
                }
                self.header(ui);
                if !recording && self.saving.is_empty() {
                    self.update_notice(ui);
                }
                if !meeting || self.view.path.is_none() {
                    self.ready_screen(ui);
                    return;
                }
                nav(ui, &mut self.view, self.commands.is_some());
                ui.add_space(-7.);
                ui.separator();
                match self.view.tab {
                    Tab::Transcript => self.transcript(ui),
                    Tab::Questions => self.questions(ui),
                    Tab::Details => self.details(ui),
                }
            });
    }

    fn header(&mut self, ui: &mut Ui) {
        let active = self.commands.is_some();
        let meeting = self.view.path.is_some();
        let narrow = ui.available_width() < 370.;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 7.;
            if active || meeting {
                let (color, state) = if self.pending.is_some() {
                    (GOLD, "Starting")
                } else if active {
                    if self.view.demo {
                        (GOLD, "Demo")
                    } else if self.view.routes.contains(&audio::Route::Reconnecting) {
                        (GOLD, if narrow { "Retrying" } else { "Reconnecting" })
                    } else {
                        (RED, if narrow { "Live" } else { "Recording" })
                    }
                } else if self.saving.contains(&self.view.id) {
                    (GOLD, "Saving")
                } else if self.view.failed {
                    (RED, "Check file")
                } else if self.view.demo {
                    (MUTED, "Demo ended")
                } else {
                    (MINT, "Saved")
                };
                dot(ui, color);
                ui.label(RichText::new(state).size(15.))
                    .on_hover_text(if self.view.demo {
                        "Demo uses sample text only."
                    } else if active && self.view.routes.contains(&audio::Route::Reconnecting) {
                        "Reconnecting audio. Open Details to see which source is unavailable."
                    } else if self.view.title.is_empty() {
                        "Open Details for recording information."
                    } else {
                        self.view.title.as_str()
                    });
                if self.pending.is_none() {
                    ui.label(
                        RichText::new(clock(self.view.duration))
                            .monospace()
                            .color(MUTED)
                            .size(14.),
                    );
                }
            } else {
                waveform(ui, 22., ACCENT);
                ui.label(heading("Transcribe"));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.x = 6.;
                let more = icon(ui, Icon::More);
                egui::Popup::menu(&more).show(|ui| {
                    ui.set_min_width(175.);
                    ui.spacing_mut().item_spacing.y = 3.;
                    if active {
                        if ui
                            .add_enabled(self.pending.is_none(), Button::new("Split now     S"))
                            .clicked()
                        {
                            self.send(Input::Split);
                            ui.close();
                        }
                        if ui
                            .add_enabled(self.pending.is_none(), Button::new("Reset recording"))
                            .on_hover_text("Save and start another meeting. Mute stays on.")
                            .clicked()
                        {
                            self.counter += 1;
                            self.pending = Some(self.counter);
                            self.send(Input::Reset(self.counter));
                            ui.close();
                        }
                    } else {
                        if ui.button("Audio sources").clicked() {
                            self.audio_open = true;
                            ui.close();
                        }
                        if ui.button("Settings").clicked() {
                            self.draft = Some(self.settings.clone());
                            ui.close();
                        }
                        if ui.button("Updates").clicked() {
                            self.updates_open = true;
                            ui.close();
                        }
                        if ui.button("Speaker profiles").clicked() {
                            self.open_profiles();
                            ui.close();
                        }
                    }
                    if ui.button("Open folder").clicked() {
                        self.folder();
                        ui.close();
                    }
                });
                if active {
                    if self.pending == Some(self.view.id) {
                        if ui.button("Cancel").clicked() {
                            self.stop();
                        }
                    } else {
                        let stop = Button::new(RichText::new("■  Stop").size(14.5).color(RED))
                            .fill(RED.gamma_multiply(0.13))
                            .corner_radius(10)
                            .min_size(vec2(78., 32.));
                        if ui.add_enabled(self.pending.is_none(), stop).clicked() {
                            self.stop();
                        }
                        if (self.settings.mic || self.view.demo)
                            && icon(ui, Icon::Mic(self.view.muted)).clicked()
                        {
                            self.view.muted = !self.view.muted;
                            self.send(Input::Mute(self.view.muted));
                            self.view.levels[0] = 0.;
                        }
                    }
                } else if meeting {
                    let new = if narrow { "New" } else { "New recording" };
                    if ui
                        .add(Button::new(RichText::new(new).color(BG)).fill(ACCENT))
                        .clicked()
                    {
                        if self.ready() {
                            self.start(false);
                        } else {
                            self.view = View::default();
                        }
                    }
                } else if ui
                    .add(Button::new(RichText::new("Settings").color(MUTED)).frame(false))
                    .clicked()
                {
                    self.draft = Some(self.settings.clone());
                }
            });
        });
    }

    fn folder(&mut self) {
        let folder = self
            .view
            .path
            .as_deref()
            .filter(|_| !self.view.demo)
            .and_then(Path::parent)
            .unwrap_or_else(|| Path::new(&self.settings.output_dir));
        if let Err(e) = open_dir(folder) {
            self.error = e.to_string();
        }
    }

    fn ready_screen(&mut self, ui: &mut Ui) {
        let compact = ui.available_height() < 265.;
        let setup = self.settings.local_model().filter(|_| self.local.is_none());
        let missing = if self.settings.local() {
            None
        } else {
            speech::check_server(&self.settings, false).err()
        };
        let percent = self
            .downloading
            .as_ref()
            .filter(|d| Some(d.model) == setup)
            .map(|d| d.percent);
        let busy = self.loading || self.commands.is_some() || percent.is_some();
        ScrollArea::vertical()
            .id_salt("start")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                ui.add_space(
                    ((ui.available_height() - if compact { 144. } else { 276. }) * 0.42).max(0.),
                );
                ui.vertical_centered(|ui| {
                    if !compact {
                        waveform(ui, 45., ACCENT);
                        ui.add_space(6.);
                    }
                    let title = if self.commands.is_some() {
                        "Opening audio devices…"
                    } else if percent.is_some() {
                        "Downloading speech model…"
                    } else if self.loading {
                        "Preparing transcription…"
                    } else if setup.is_some() || missing.is_some() {
                        "Set up transcription"
                    } else if !self.ready() {
                        "Choose audio sources"
                    } else {
                        "Ready to record"
                    };
                    ui.label(RichText::new(title).size(if compact { 18. } else { 24. }));
                    let sources = match (self.settings.mic, self.settings.system) {
                        (true, true) => "Microphone + system audio",
                        (true, false) => "Microphone only",
                        (false, true) => "System audio only",
                        _ => "Select audio sources",
                    };
                    if !busy
                        && ui
                            .add(
                                Button::new(RichText::new(format!("{sources}  ›")).color(ACCENT))
                                    .frame(false),
                            )
                            .clicked()
                    {
                        self.audio_open = true;
                    }
                    if !compact {
                        ui.add_space(8.);
                    }
                    if busy {
                        if let Some(p) = percent {
                            download_progress(ui, p);
                            if ui.button("Cancel download").clicked() {
                                self.downloading = None;
                            }
                        } else {
                            ui.spinner();
                        }
                    } else if let Some(model) = setup {
                        if ui.add(primary(&model.download_label(), ACCENT)).clicked() {
                            self.download(model);
                        }
                        let server = Button::new(
                            RichText::new("Use an API key or your own server").color(ACCENT),
                        );
                        if ui.add(server.frame(false)).clicked() {
                            let mut draft = self.settings.clone();
                            draft.transcribe_api = "openai".into();
                            self.draft = Some(draft);
                            self.providers.show_transcription();
                        }
                    } else if let Some(e) = &missing {
                        let open = primary("Open transcription settings", ACCENT);
                        if ui.add(open).clicked() {
                            self.draft = Some(self.settings.clone());
                            self.providers.show_transcription();
                        }
                        ui.colored_label(GOLD, e.to_string());
                    } else if ui
                        .add_enabled(
                            self.ready(),
                            primary("Start recording", ACCENT)
                                .min_size(vec2(190., 40.))
                                .corner_radius(12),
                        )
                        .clicked()
                    {
                        self.start(false);
                    }
                    if !busy
                        && self.saving.is_empty()
                        && ui
                            .add(
                                Button::new(
                                    RichText::new("Try a demo without audio")
                                        .color(MUTED)
                                        .size(13.),
                                )
                                .frame(false),
                            )
                            .clicked()
                    {
                        self.start(true);
                    }
                    if !compact {
                        ui.add_space(12.);
                    }
                    if !self.settings.local() && missing.is_none() {
                        ui.colored_label(GOLD, "Audio goes to your transcription server.");
                    }
                    if self.settings.answer_enabled || self.settings.llm_enabled {
                        ui.colored_label(GOLD, "Optional AI services enabled");
                    } else if let Some(model) = self.settings.local_model()
                        && !compact
                    {
                        let label = model.label(self.local.as_ref());
                        ui.add(
                            egui::Label::new(RichText::new(label).size(13.).color(MUTED))
                                .truncate(),
                        );
                    }
                });
            });
    }

    fn transcript(&mut self, ui: &mut Ui) {
        let v = &mut self.view;
        let mut selected = None;
        let locate = v.locate.take();
        let resized = v.width != ui.available_width();
        if resized {
            v.width = ui.available_width();
            v.heights.clear();
        }
        let restore = v
            .scroll_anchor
            .take()
            .filter(|_| resized && locate.is_none());
        let scroll = ScrollArea::vertical()
            .id_salt((v.id, Tab::Transcript))
            .stick_to_bottom(locate.is_none())
            .animated(false)
            .auto_shrink([false, false])
            .show_viewport(ui, |ui, viewport| {
                let scroll_top = ui.cursor().top() + viewport.top();
                if v.lines.is_empty() && v.drafts.iter().all(Option::is_none) {
                    ui.add_space(((ui.available_height() - 90.) * 0.42).max(0.));
                    ui.vertical_centered(|ui| {
                        waveform(ui, 32., MUTED);
                        ui.label(if v.transcribing {
                            "Transcribing…"
                        } else if self.commands.is_some()
                            && v.routes.contains(&audio::Route::Reconnecting)
                        {
                            "Reconnecting audio…"
                        } else if self.commands.is_some() {
                            "Listening for speech…"
                        } else if self.saving.contains(&v.id) {
                            "Finishing transcription…"
                        } else {
                            "No speech transcribed"
                        });
                    });
                }
                ui.add_space(2.);
                let mut previous: Option<&Line> = None;
                for lines in v.lines.chunk_by(Line::continues_sentence_with) {
                    let heading = previous.is_none_or(|p| !p.same_speaker(&lines[0]));
                    previous = lines.last();
                    let first = &lines[0];
                    let line = &lines[lines.len() - 1];
                    let top = ui.cursor().top();
                    if let Some(id) = locate
                        && lines.iter().any(|line| line.id == id)
                    {
                        ui.scroll_to_cursor(Some(Align::Min));
                    }
                    // Skip text layout and painting for measured turns outside
                    // the visible area. The scroll range still covers every line.
                    if let Some(&(first_id, cached_heading, height)) = v.heights.get(&line.id)
                        && first_id == first.id
                        && cached_heading == heading
                        && (top > ui.clip_rect().bottom() || top + height < ui.clip_rect().top())
                    {
                        ui.add_space(height);
                        continue;
                    }
                    let photo = self
                        .avatars
                        .entry(line.name.clone())
                        .or_insert_with(|| avatar(ui.ctx(), &line.name));
                    if turn(
                        ui,
                        lines,
                        heading,
                        v.color(&line.name),
                        photo.as_ref(),
                        &v.questions,
                    ) {
                        selected = Some(line.name.clone());
                    }
                    // Rewrapping earlier turns changes their combined height.
                    // Keep the reader on the same text instead of the same pixel.
                    let y = top - scroll_top;
                    let height = ui.min_rect().bottom() - top;
                    if v.scroll_anchor.is_none() && y + height > 0. {
                        v.scroll_anchor = Some((first.id, y));
                    }
                    if let Some((id, old_y)) = restore
                        && lines.iter().any(|l| l.id == id)
                    {
                        let target_y = if old_y + height > 0. { old_y } else { 0. };
                        ui.scroll_with_delta(vec2(0., target_y - y));
                    }
                    ui.add_space(6.);
                    v.heights
                        .insert(line.id, (first.id, heading, ui.cursor().top() - top));
                }
                for (speaker, text) in v.drafts.iter().flatten() {
                    ui.label(
                        RichText::new(format!("{speaker} · Draft"))
                            .color(MUTED)
                            .size(13.),
                    );
                    ui.label(RichText::new(text).italics().color(MUTED).size(16.));
                }
                if v.transcribing && !v.lines.is_empty() {
                    ui.colored_label(MUTED, "Transcribing…");
                }
                viewport.top()
            });
        let at_end = scroll.state.offset.y >= scroll.content_size.y - scroll.inner_rect.height();
        if at_end {
            v.scroll_anchor = None;
        }
        // ScrollArea applies its new offset after painting. Repeat the layout
        // before presenting a frame at the obsolete offset (sometimes blank).
        if scroll.inner != scroll.state.offset.y && (resized || at_end || locate.is_some()) {
            ui.ctx().request_discard("Apply transcript scroll position");
        }
        if let Some(name) = selected {
            v.select(&name);
            v.tab = Tab::Details;
        }
    }

    fn questions(&mut self, ui: &mut Ui) {
        let v = &mut self.view;
        let server = self.settings.answer_enabled && !v.demo;
        let mut send = false;
        let mut locate = None;
        ui.with_layout(Layout::bottom_up(Align::Min), |ui| {
            ui.horizontal(|ui| {
                let pending = v.manual_pending();
                let input = ui.add_sized(
                    vec2((ui.available_width() - 76.).max(90.), 34.),
                    egui::TextEdit::singleline(&mut v.input)
                        .hint_text(if server {
                            "Ask about this meeting…"
                        } else {
                            "Ask about the transcript…"
                        })
                        .margin(egui::Margin::symmetric(8, 7)),
                );
                if v.focus_input {
                    input.request_focus();
                    v.focus_input = false;
                }
                let enter = input.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
                let can_ask = !pending && !v.input.trim().is_empty();
                let button =
                    Button::new(RichText::new(if pending { "…" } else { "Ask" }).color(BG))
                        .fill(ACCENT)
                        .min_size(vec2(64., 34.));
                send = (ui.add_enabled(can_ask, button).clicked() || enter) && can_ask;
            });
            ui.allocate_ui_with_layout(ui.available_size(), Layout::top_down(Align::Min), |ui| {
                ScrollArea::vertical()
                    .id_salt((v.id, Tab::Questions))
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.label(
                            RichText::new(if v.demo {
                                "Demo  ·  Transcript matches only"
                            } else if !server {
                                "Local matches  ·  Enable AI answers in Settings"
                            } else {
                                "AI suggestions  ·  Check before using"
                            })
                            .color(MUTED)
                            .size(13.),
                        );
                        if v.questions.is_empty() {
                            ui.label(
                                "Spoken questions will appear here. You can also type your own.",
                            );
                        }
                        for q in &v.questions {
                            ui.add_space(3.);
                            let source = q.line.and_then(|id| v.lines.iter().find(|l| l.id == id));
                            if let Some(line) = source {
                                if ui
                                    .link(
                                        RichText::new(format!(
                                            "{}   {}",
                                            line.name,
                                            clock(line.at as u64)
                                        ))
                                        .color(v.color(&line.name)),
                                    )
                                    .on_hover_text("Show in transcript")
                                    .clicked()
                                {
                                    locate = Some(line.id);
                                }
                            } else {
                                ui.colored_label(ACCENT, "You asked");
                            }
                            ui.label(RichText::new(&q.text).size(16.));
                            match &q.reply {
                                Reply::Suggested(text) => suggestion(ui, text),
                                Reply::Waiting => {
                                    ui.colored_label(MUTED, "Drafting an answer…");
                                }
                                Reply::Failed(error) => {
                                    ui.colored_label(GOLD, error);
                                }
                                Reply::Local => {}
                            }
                            if let Some(line) = q.quote(&v.lines) {
                                let label = if source.is_some() && q.excerpt != Some(line.id) {
                                    "Next reply"
                                } else {
                                    "Transcript match"
                                };
                                if ui
                                    .link(
                                        RichText::new(format!(
                                            "{label}  ·  {}  ·  {}",
                                            line.name,
                                            clock(line.at as u64)
                                        ))
                                        .color(MUTED)
                                        .size(13.),
                                    )
                                    .on_hover_text("Show in transcript")
                                    .clicked()
                                {
                                    locate = Some(line.id);
                                }
                                ui.label(&line.text);
                            } else if source.is_none() && matches!(q.reply, Reply::Local) {
                                ui.colored_label(
                                    MUTED,
                                    "No matching statement yet. Try a name or keyword.",
                                );
                            }
                            ui.separator();
                        }
                        if std::mem::take(&mut v.scroll_questions) {
                            ui.scroll_to_cursor(Some(Align::Max));
                        }
                    });
            });
        });
        if let Some(id) = locate {
            v.tab = Tab::Transcript;
            v.locate = Some(id);
        }
        if send {
            self.ask();
        }
    }
    fn details(&mut self, ui: &mut Ui) {
        let active = self.commands.is_some();
        let who = self.view.selected.clone();
        ScrollArea::vertical()
            .id_salt((self.view.id, Tab::Details, active, who))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if !self.view.title.is_empty() {
                    ui.label(heading(&self.view.title));
                }
                if active && self.view.selected.is_empty() {
                    self.audio_sources(ui);
                }
                if !self.view.lines.is_empty() {
                    ui.label(heading(if active { "Speakers" } else { "Talk time" }));
                    self.speakers(ui, active);
                    ui.separator();
                }
                if active && !self.view.selected.is_empty() {
                    self.audio_sources(ui);
                }
                if self.view.demo {
                    ui.colored_label(GOLD, "Demo only. No audio or profiles saved.");
                } else {
                    if let Some(path) = &self.view.path {
                        ui.label(
                            RichText::new(path.file_name().unwrap_or_default().to_string_lossy())
                                .color(MUTED),
                        );
                    }
                    if ui.button("Open folder").clicked() {
                        self.folder();
                    }
                }
                let mut notes = self
                    .view
                    .lines
                    .iter()
                    .filter(|l| !l.mood.is_empty() || !l.hits.is_empty() || !l.fact.is_empty())
                    .peekable();
                if notes.peek().is_some() {
                    ui.separator();
                    ui.label(heading("Live checks"));
                    for line in notes {
                        ui.label(line.format());
                        ui.colored_label(
                            MUTED,
                            [line.mood.clone(), line.fact.clone(), line.hits.join(", ")]
                                .into_iter()
                                .filter(|s| !s.is_empty())
                                .collect::<Vec<_>>()
                                .join(" · "),
                        );
                    }
                }
            });
    }

    fn speakers(&mut self, ui: &mut Ui, active: bool) {
        let v = &mut self.view;
        if !active && v.stats.is_none() {
            v.stats = Some(store::stats(&v.lines));
        }
        let mut names = v.colors.keys().cloned().collect::<Vec<_>>();
        names.sort();
        for name in names {
            let color = v.color(&name);
            let photo = self
                .avatars
                .entry(name.clone())
                .or_insert_with(|| avatar(ui.ctx(), &name));
            let hit = ui
                .horizontal(|ui| {
                    let icon = person(ui, &name, color, photo.as_ref());
                    let label = ui.add_sized(
                        vec2((ui.available_width() - 130.).max(60.), 30.),
                        Button::new(RichText::new(&name).color(color))
                            .truncate()
                            .selected(v.selected == name)
                            .frame(false),
                    );
                    let action = ui
                        .with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if let Some(s) = v.stats.as_ref().and_then(|s| s.speakers.get(&name)) {
                                ui.add(
                                    egui::Label::new(format!(
                                        "{:.0}%  ·  {}",
                                        s.talk_share * 100.,
                                        clock(s.talk_seconds as u64)
                                    ))
                                    .sense(Sense::click()),
                                )
                                .clicked()
                            } else {
                                ui.link(if v.selected == name {
                                    "Cancel"
                                } else {
                                    "Rename"
                                })
                                .clicked()
                            }
                        })
                        .inner;
                    icon || label.clicked() || action
                })
                .inner;
            if hit {
                if v.selected == name {
                    v.select("");
                } else {
                    v.select(&name);
                }
            }
            if let Some(s) = v.stats.as_ref().and_then(|s| s.speakers.get(&name)) {
                let (r, _) = ui.allocate_exact_size(vec2(ui.available_width(), 4.), Sense::hover());
                ui.painter().rect_filled(r, 2, BORDER);
                ui.painter().rect_filled(
                    egui::Rect::from_min_size(r.min, vec2(r.width() * s.talk_share as f32, 4.)),
                    2,
                    color,
                );
                ui.colored_label(
                    MUTED,
                    format!(
                        "{} words   ·   {:.0} wpm   ·   {} question{}",
                        s.words,
                        s.wpm,
                        s.questions,
                        if s.questions == 1 { "" } else { "s" }
                    ),
                );
                if v.selected == name {
                    ui.label(format!(
                        "{} turns  ·  {} fillers  ·  {} interruptions",
                        s.utterances, s.fillers, s.interruptions
                    ));
                    ui.label(s.top_topics.join("  ·  "));
                }
            } else if active && v.selected == name {
                ui.horizontal(|ui| {
                    ui.add_sized(
                        vec2(ui.available_width() - 94., 30.),
                        egui::TextEdit::singleline(&mut v.rename),
                    );
                    let new = v.rename.trim();
                    if ui
                        .add_enabled(!new.is_empty() && new != name, Button::new("Rename"))
                        .clicked()
                        && let Some(tx) = &self.commands
                    {
                        let _ = tx.send(Input::Rename(name.clone(), new.into()));
                    }
                });
            }
        }
        if active {
            ui.colored_label(MUTED, "Statistics are available after you stop.");
        }
    }

    fn close_options(&mut self) {
        self.updates_open = false;
        self.audio_open = false;
        self.draft = None;
        self.providers = Default::default();
        self.profiles = None;
        self.delete.clear();
    }

    fn options(&mut self, ui: &mut Ui) {
        let editing = self.draft.is_some();
        let title = if self.updates_open {
            "Updates"
        } else if self.audio_open {
            "Audio"
        } else if editing {
            "Settings"
        } else {
            "Speaker profiles"
        };
        let mut close = false;
        ui.horizontal(|ui| {
            ui.label(heading(title));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if editing
                    && ui.add(primary("Save", ACCENT)).clicked()
                    && let Some(draft) = self.draft.clone()
                    && self.save_keys(&draft)
                    && self.save(&draft)
                {
                    if self.settings.local_model() != draft.local_model() {
                        self.local = None;
                    }
                    self.settings = draft;
                    self.error.clear();
                    close = true;
                    self.load();
                }
                if ui.button(if editing { "Cancel" } else { "Back" }).clicked() {
                    close = true;
                }
            });
        });
        ui.separator();
        ScrollArea::vertical()
            .id_salt(title)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if self.updates_open {
                    self.update_screen(ui);
                } else if let Some(draft) = self.draft.as_mut() {
                    let percent = self.downloading.as_ref().map(|d| (d.model, d.percent));
                    if let Some(model) = preferences::show(
                        ui,
                        draft,
                        &mut self.providers,
                        self.local.as_ref(),
                        percent,
                    ) {
                        self.download(model);
                    }
                } else if self.audio_open {
                    self.audio_sources(ui);
                    let language = if self.settings.local_model() == Some(speech::PARAKEET) {
                        "Automatic"
                    } else {
                        self.settings.language().unwrap_or("Automatic")
                    };
                    ui.label(format!("Language  ·  {language}"));
                } else {
                    self.book(ui);
                }
            });
        if close {
            self.close_options();
        }
    }

    fn book(&mut self, ui: &mut Ui) {
        let Some(book) = self.profiles.as_mut() else {
            return;
        };
        let mut remove = None;
        if book.is_empty() {
            ui.label("Profiles appear here after you save a meeting.");
        }
        for (name, s) in book.iter() {
            profile_numbers(ui, name, s);
            ui.horizontal_wrapped(|ui| {
                if ui.button("Set picture…").clicked()
                    && let Some(path) = choose_picture()
                {
                    match save_picture(name, &path) {
                        Ok(()) => {
                            self.avatars.remove(name);
                        }
                        Err(e) => self.error = e.to_string(),
                    }
                }
                if self.delete == *name {
                    if ui.button("Confirm delete").clicked() {
                        remove = Some(name.clone());
                    }
                    if ui.button("Cancel").clicked() {
                        self.delete.clear();
                    }
                } else if ui.button("Delete profile").clicked() {
                    self.delete = name.clone();
                }
            });
            ui.separator();
        }
        if let Some(name) = remove {
            match store::update_profiles(Path::new(&self.settings.output_dir), |p| {
                p.remove(&name);
            }) {
                Ok(()) => {
                    book.remove(&name);
                    self.delete.clear();
                }
                Err(e) => self.error = format!("{e:#}"),
            }
        }
    }
    fn audio_sources(&mut self, ui: &mut Ui) {
        let active = self.commands.is_some();
        let demo = active && self.view.demo;
        ui.horizontal(|ui| {
            ui.label(heading("Audio sources"));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if !active
                    && ui
                        .add_enabled(!self.scanning, Button::new("Refresh").small())
                        .clicked()
                {
                    self.rescan();
                }
            });
        });
        ui.add_space(4.);
        let mut changed = false;
        for i in 0..2 {
            let (label, on, selected, options) = if i == 0 {
                (
                    "Microphone",
                    &mut self.settings.mic,
                    &mut self.settings.input_device_name,
                    &self.devices.mic,
                )
            } else {
                (
                    "System audio",
                    &mut self.settings.system,
                    &mut self.settings.output_device_name,
                    &self.devices.system,
                )
            };
            ui.push_id(i, |ui| {
                if active {
                    let enabled = demo || *on;
                    let muted = i == 0 && self.view.muted;
                    let route = self.view.routes[i];
                    let device = if !enabled {
                        "Off"
                    } else if muted {
                        "Muted"
                    } else if demo {
                        "Demo audio"
                    } else if route == audio::Route::Reconnecting {
                        "Reconnecting…"
                    } else if route == audio::Route::Fallback {
                        "System default (temporary)"
                    } else if selected.is_empty() {
                        "System default"
                    } else {
                        selected.as_str()
                    };
                    let color = if muted || route != audio::Route::Selected {
                        GOLD
                    } else {
                        MUTED
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(label).strong());
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            ui.add(
                                egui::Label::new(RichText::new(device).color(color).size(13.))
                                    .truncate(),
                            );
                        });
                    });
                    if enabled {
                        meter(
                            ui,
                            self.view.levels[i],
                            self.settings.silence_threshold,
                            if i == 0 { ACCENT } else { MINT },
                        );
                    }
                    return;
                }
                ui.scope(|ui| {
                    changed |= ui.checkbox(on, RichText::new(label).strong()).changed();
                    if *on {
                        egui::ComboBox::from_id_salt("device")
                            .width(ui.available_width())
                            .truncate()
                            .selected_text(if selected.is_empty() {
                                "System default"
                            } else {
                                selected.as_str()
                            })
                            .show_ui(ui, |ui| {
                                changed |= ui
                                    .selectable_value(selected, String::new(), "System default")
                                    .changed();
                                for name in options {
                                    changed |=
                                        ui.selectable_value(selected, name.clone(), name).changed();
                                }
                            });
                    }
                });
            });
        }
        if active && !demo {
            ui.colored_label(
                MUTED,
                format!(
                    "Pause below the marker for {} s to transcribe.",
                    self.settings.silence_duration
                ),
            );
        }
        if !demo && self.settings.mic && self.settings.system {
            let help = "Use playback as a reference to remove speaker sound from the microphone. Turn off if your voice sounds clipped.";
            if active {
                let mode = if self.settings.echo_cancellation {
                    "Automatic"
                } else {
                    "Off"
                };
                ui.label(RichText::new(format!("Echo cancellation  ·  {mode}")).color(MUTED))
                    .on_hover_text(help);
            } else {
                changed |= ui
                    .checkbox(
                        &mut self.settings.echo_cancellation,
                        "Auto echo cancellation",
                    )
                    .on_hover_text(help)
                    .changed();
            }
        }
        if !demo {
            let label = self.settings.local_model().map_or_else(
                || "Server transcription".into(),
                |model| model.label(self.local.as_ref()),
            );
            ui.colored_label(MUTED, label);
        }
        if changed {
            self.auto = false;
            if self.settings.mic || self.settings.system {
                self.save(&self.settings.clone());
            }
        }
        ui.add_space(5.);
        ui.separator();
    }
}
