use crate::{
    codex, insights, keys,
    settings::{Check, Settings},
    speech::{LocalModel, PARAKEET, Speech, base_url, check_server, server},
    ui::{ACCENT, MUTED, download_progress},
};
use crossbeam_channel::{Receiver, bounded};
use eframe::egui::{self, RichText, Ui};

fn field(ui: &mut Ui, label: &str, value: &mut String) -> bool {
    labelled(ui, label, egui::TextEdit::singleline(value))
}

fn labelled(ui: &mut Ui, label: &str, input: egui::TextEdit) -> bool {
    if ui.available_width() < 380. {
        ui.label(label);
        return ui.add(input.desired_width(ui.available_width())).changed();
    }
    ui.horizontal(|ui| {
        ui.add_sized(
            [142., 24.],
            egui::Label::new(label).halign(egui::Align::LEFT),
        );
        ui.add(input.desired_width(ui.available_width())).changed()
    })
    .inner
}

/// A key typed in Settings. Save moves it to the system store. It never becomes
/// part of the settings, so it cannot end up in a file.
#[derive(Default)]
struct KeyEdit {
    text: String,
    remove: bool,
}

impl KeyEdit {
    fn typed(&self) -> Option<&str> {
        Some(self.text.trim()).filter(|key| !key.is_empty())
    }

    /// Returns whether the key for this server may have changed.
    fn show(&mut self, ui: &mut Ui, url: &str, var: &mut String) -> bool {
        let server = server(url).ok();
        let saved = server.as_deref().is_some_and(keys::saved);
        let hint = if saved {
            "Paste a new key to replace it"
        } else {
            "Paste a key if the server needs one"
        };
        let input = egui::TextEdit::singleline(&mut self.text)
            .password(true)
            .hint_text(RichText::new(hint).color(MUTED));
        let mut changed = labelled(ui, "API key", input);
        if self.typed().is_some() {
            if let Some(server) = server {
                let note = format!(
                    "Save keeps the key in {}. Only {server} gets it.",
                    keys::STORE
                );
                ui.colored_label(MUTED, note);
            }
        } else if saved {
            ui.horizontal_wrapped(|ui| {
                let (note, button) = if self.remove {
                    ("The key is removed when you save.".into(), "Keep key")
                } else {
                    (format!("Key saved in {}.", keys::STORE), "Remove key")
                };
                ui.colored_label(MUTED, note);
                if ui.small_button(button).clicked() {
                    self.remove = !self.remove;
                }
            });
        }
        egui::CollapsingHeader::new("Use an environment variable")
            .default_open(!saved && !var.is_empty() && var != "OPENAI_API_KEY")
            .show(ui, |ui| {
                changed |= field(ui, "Key variable", var);
                ui.colored_label(MUTED, "Used only when no key is saved for this server.");
            });
        changed
    }
}

fn scope(ui: &mut Ui, id: &str, target: &mut String) {
    egui::ComboBox::from_id_salt(id)
        .selected_text(if target == "manual" {
            "Typed only"
        } else {
            target.as_str()
        })
        .show_ui(ui, |ui| {
            if id == "answers" {
                ui.selectable_value(target, "manual".into(), "Typed only");
            }
            for opt in ["everyone", "me", "others"] {
                ui.selectable_value(target, opt.into(), opt);
            }
        });
}

#[derive(Default)]
enum Lookup<T> {
    #[default]
    Idle,
    Loading(Receiver<anyhow::Result<T>>),
    Loaded(anyhow::Result<T>),
}

impl<T: Send + 'static> Lookup<T> {
    fn start(&mut self, ui: &Ui, job: impl FnOnce() -> anyhow::Result<T> + Send + 'static) {
        let (tx, rx) = bounded(1);
        *self = Self::Loading(rx);
        let ctx = ui.ctx().clone();
        std::thread::spawn(move || {
            let _ = tx.send(job());
            ctx.request_repaint();
        });
    }

    fn poll(&mut self) {
        if let Self::Loading(rx) = self
            && let Ok(result) = rx.try_recv()
        {
            *self = Self::Loaded(result);
        }
    }
}

#[derive(Default)]
pub struct Providers {
    servers: [Lookup<Vec<String>>; 2],
    // For live checks, answers and transcription.
    keys: [KeyEdit; 3],
    cli: Lookup<codex::Installation>,
    cli_path: Option<String>,
    catalog: Lookup<Vec<codex::Model>>,
    // Whether this model is on disk. Checked once, not on every frame.
    model: Option<(LocalModel, bool)>,
    show_transcription: bool,
}

impl Providers {
    pub fn recheck_model(&mut self) {
        self.model = None;
    }

    #[cfg(test)]
    pub(crate) fn set_model_missing(&mut self, model: LocalModel) {
        self.model = Some((model, false));
    }

    /// Saves or removes the keys that the user changed for the servers in use.
    pub fn save_keys(&mut self, s: &Settings) -> anyhow::Result<()> {
        let chat = |enabled: bool, api: &str| enabled && api != codex::PROVIDER;
        let urls = [
            chat(s.llm_enabled, &s.llm_api).then_some(s.llm_base_url.as_str()),
            chat(s.answer_enabled, &s.answer_api).then_some(s.answer_base_url.as_str()),
            (!s.local()).then(|| base_url(s)),
        ];
        for (edit, url) in self.keys.iter_mut().zip(urls) {
            let Some(url) = url else { continue };
            if let Some(key) = edit.typed() {
                keys::save(&server(url)?, key)?;
            } else if edit.remove {
                keys::remove(&server(url)?)?;
            }
            *edit = KeyEdit::default();
        }
        Ok(())
    }

    /// Scroll to the transcription settings the next time they are drawn.
    pub fn show_transcription(&mut self) {
        self.show_transcription = true;
    }

    fn has_model(&mut self, model: LocalModel) -> bool {
        match self.model {
            Some((checked, found)) if checked == model => found,
            _ => {
                let found = model.find().is_some();
                self.model = Some((model, found));
                found
            }
        }
    }

    fn detect(&mut self, ui: &mut Ui, path: &mut String) {
        ui.label("Codex executable");
        let input = ui.add(
            egui::TextEdit::singleline(path)
                .hint_text("Automatic")
                .desired_width(ui.available_width()),
        );
        let current = self.cli_path.as_deref() == Some(path.as_str());
        if ui.button("Check Codex CLI").clicked()
            || self.cli_path.is_none()
            || (input.lost_focus() && !current)
        {
            self.cli_path = Some(path.clone());
            self.catalog = Lookup::Idle;
            let path = path.clone();
            self.cli.start(ui, move || codex::check(&path));
        }
        self.cli.poll();
        if self.cli_path.as_deref() == Some(path.as_str()) {
            match &self.cli {
                Lookup::Loaded(Ok(cli)) => {
                    ui.colored_label(
                        egui::Color32::LIGHT_GREEN,
                        format!("Codex CLI {} ready", cli.version),
                    )
                    .on_hover_text(cli.path.display().to_string());
                }
                Lookup::Loaded(Err(e)) => {
                    ui.colored_label(egui::Color32::LIGHT_YELLOW, format!("{e:#}"));
                }
                _ => {
                    ui.label("Checking Codex CLI…");
                }
            }
        }
    }

    fn codex(&mut self, ui: &mut Ui, path: &str, model: &mut String, effort: &mut String) {
        ui.colored_label(MUTED, "Uses your Codex sign-in. Meeting text goes to the model provider. Each request counts toward your usage.");
        let Lookup::Loaded(Ok(installation)) = &self.cli else {
            return;
        };
        if self.cli_path.as_deref() != Some(path) {
            return;
        }
        if matches!(self.catalog, Lookup::Idle) {
            let path = installation.path.clone();
            self.catalog.start(ui, move || codex::models(&path));
        }
        self.catalog.poll();
        let models = match &self.catalog {
            Lookup::Loaded(Ok(models)) => models,
            Lookup::Loaded(Err(e)) => {
                ui.colored_label(egui::Color32::LIGHT_YELLOW, e.to_string());
                if ui.button("Retry").clicked() {
                    self.catalog = Lookup::Idle;
                    ui.ctx().request_repaint();
                }
                return;
            }
            _ => {
                ui.label("Loading Codex models…");
                return;
            }
        };
        let choices = models.iter().map(|m| (m.slug.as_str(), m.label()));
        if choice(ui, "Model", model, "Codex default", choices) {
            effort.clear();
        }
        let selected = models.iter().find(|m| m.slug == *model);
        let levels = selected.map_or(&[][..], |m| m.supported_reasoning_levels.as_slice());
        let default = selected
            .and_then(|m| m.default_reasoning_level.as_deref())
            .map_or_else(|| "Default".to_owned(), |d| format!("Default ({d})"));
        ui.add_enabled_ui(!levels.is_empty() || !effort.is_empty(), |ui| {
            let choices = levels
                .iter()
                .map(|l| (l.effort.as_str(), l.effort.as_str()));
            choice(ui, "Reasoning", effort, &default, choices);
        });
    }
}

fn choice<'a>(
    ui: &mut Ui,
    label: &str,
    selected: &mut String,
    default: &str,
    options: impl Iterator<Item = (&'a str, &'a str)> + Clone,
) -> bool {
    let title = if selected.is_empty() {
        default
    } else {
        options
            .clone()
            .find(|(id, _)| id == selected)
            .map_or(selected.as_str(), |(_, name)| name)
    }
    .to_owned();
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.add_sized(
            [85., 24.],
            egui::Label::new(label).halign(egui::Align::LEFT),
        );
        egui::ComboBox::from_id_salt(label)
            .width(ui.available_width())
            .truncate()
            .selected_text(title)
            .show_ui(ui, |ui| {
                changed |= ui
                    .selectable_value(selected, String::new(), default)
                    .changed();
                for (id, name) in options {
                    changed |= ui.selectable_value(selected, id.to_owned(), name).changed();
                }
            });
    });
    changed
}

impl Lookup<Vec<String>> {
    fn show(
        &mut self,
        ui: &mut Ui,
        (api, url, var): (&str, &str, &str),
        typed: Option<&str>,
        model: &mut String,
    ) {
        self.poll();
        ui.horizontal(|ui| {
            if matches!(self, Self::Loading(_)) {
                ui.spinner();
                ui.label("Listing models…");
                return;
            }
            if ui.button("List models").clicked() {
                let (api, url, var) = (api.to_owned(), url.to_owned(), var.to_owned());
                let typed = typed.map(str::to_owned);
                self.start(ui, move || insights::models(&api, &url, &var, typed));
            }
            if let Self::Loaded(Ok(names)) = self {
                egui::ComboBox::from_id_salt("models")
                    .width(ui.available_width())
                    .truncate()
                    .selected_text("Choose a model…")
                    .show_ui(ui, |ui| {
                        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                        for name in names.iter() {
                            ui.selectable_value(model, name.clone(), name);
                        }
                    });
            }
        });
        if let Self::Loaded(Err(e)) = self {
            ui.colored_label(
                egui::Color32::LIGHT_YELLOW,
                format!("Could not list models. {e:#}"),
            );
        }
    }
}

fn provider(ui: &mut Ui, s: &mut Settings, answer: bool, providers: &mut Providers) {
    let (api, url, model, var, effort) = if answer {
        (
            &mut s.answer_api,
            &mut s.answer_base_url,
            &mut s.answer_model,
            &mut s.answer_api_key_env,
            &mut s.answer_reasoning_effort,
        )
    } else {
        (
            &mut s.llm_api,
            &mut s.llm_base_url,
            &mut s.llm_model,
            &mut s.llm_api_key_env,
            &mut s.llm_reasoning_effort,
        )
    };
    let picker = &mut providers.servers[usize::from(answer)];
    let key = &mut providers.keys[usize::from(answer)];
    ui.horizontal_wrapped(|ui| {
        for (value, label, base) in [
            ("ollama", "Ollama", "http://127.0.0.1:11434"),
            ("llama-server", "llama-server", "http://127.0.0.1:8080"),
            (codex::PROVIDER, "Codex CLI", ""),
            ("openai", "OpenAI compatible", "http://127.0.0.1:8080/v1"),
            ("laya", "Laya", "http://127.0.0.1:8765"),
        ] {
            if answer && value == "laya" {
                continue;
            }
            if ui
                .add(egui::Button::selectable(api == value, label))
                .clicked()
                && api != value
            {
                *api = value.into();
                effort.clear();
                *url = base.into();
                var.clear();
                *key = KeyEdit::default();
                model.clear();
                *picker = Lookup::Idle;
            }
        }
    });
    if api == codex::PROVIDER {
        if answer {
            ui.checkbox(&mut s.answer_codex_web_search, "Allow web search");
            ui.checkbox(
                &mut s.answer_codex_connected_sources,
                "Use connected Codex apps and plugins",
            );
            if s.answer_codex_web_search || s.answer_codex_connected_sources {
                ui.colored_label(
                    MUTED,
                    "Lookups may send parts of the question or transcript to search or connected services.",
                );
            }
        }
        providers.codex(ui, &s.codex_path, model, effort);
        return;
    }
    // Drop the receiver too, so a late reply cannot populate another server's list.
    if field(ui, "Server URL", url) {
        key.remove = false;
        *picker = Lookup::Idle;
    }
    if key.show(ui, url, var) {
        *picker = Lookup::Idle;
    }
    if api != "laya" {
        field(ui, "Model", model);
        picker.show(ui, (api, url, var), key.typed(), model);
        if api == "llama-server" {
            ui.colored_label(
                MUTED,
                "Leave Model blank for a single loaded model. Choose one in router mode.",
            );
        } else if model.trim().is_empty() {
            ui.colored_label(
                egui::Color32::LIGHT_YELLOW,
                "Choose a chat model or enter its name.",
            );
        }
    }
}

/// Returns a speech model if the user asked to download it.
pub fn show(
    ui: &mut Ui,
    s: &mut Settings,
    providers: &mut Providers,
    local: Option<&Speech>,
    downloading: Option<(LocalModel, u64)>,
) -> Option<LocalModel> {
    let mut download = None;
    ui.spacing_mut().item_spacing.y = 9.;
    ui.spacing_mut().slider_width = (ui.available_width() - 230.).clamp(50., 110.);
    ui.label(RichText::new("Recording").strong().size(17.).color(ACCENT));
    field(ui, "Your name", &mut s.your_name);
    field(ui, "Remote speaker", &mut s.remote_speaker_name);
    field(ui, "Language", &mut s.languages);
    ui.label(
        RichText::new("Use auto for detection or a language code such as en, lv, de or ru.")
            .color(MUTED),
    );
    field(ui, "Names & keywords", &mut s.keywords);
    #[cfg(windows)]
    field(ui, "Teams title prefix", &mut s.teams_window_name);
    #[cfg(windows)]
    ui.checkbox(&mut s.webex_speaker_detection, "Detect Webex speakers");
    ui.horizontal(|ui| {
        let width = (ui.available_width() - 100.).max(200.);
        ui.allocate_ui_with_layout(
            egui::vec2(width, 28.),
            egui::Layout::top_down(egui::Align::Min),
            |ui| field(ui, "Save to", &mut s.output_dir),
        );
        if ui.button("Browse…").clicked()
            && let Some(p) = rfd::FileDialog::new().pick_folder()
        {
            s.output_dir = p.to_string_lossy().into();
        }
    });
    ui.checkbox(&mut s.auto_start, "Start recording automatically on launch");
    ui.checkbox(&mut s.minimize_on_record, "Minimize when recording starts");
    ui.separator();
    let title = ui.label(
        RichText::new("Transcription")
            .strong()
            .size(17.)
            .color(ACCENT),
    );
    if std::mem::take(&mut providers.show_transcription) {
        title.scroll_to_me_animation(Some(egui::Align::Min), egui::style::ScrollAnimation::none());
    }
    ui.horizontal(|ui| {
        ui.selectable_value(&mut s.transcribe_api, "local".into(), "On device");
        ui.selectable_value(&mut s.transcribe_api, "openai".into(), "OpenAI compatible");
    });
    if let Some(model) = s.local_model() {
        ui.colored_label(MUTED, model.label(local)).on_hover_text(
            "Automatically uses a compatible GPU when available, otherwise the CPU.",
        );
        match downloading {
            Some((current, percent)) if current == model => download_progress(ui, percent),
            _ if providers.has_model(model) => {}
            _ => {
                let button = egui::Button::new(model.download_label());
                if ui.add_enabled(downloading.is_none(), button).clicked() {
                    download = Some(model);
                }
                ui.colored_label(
                    MUTED,
                    "Needed once. Comes from Hugging Face, then works offline.",
                );
            }
        }
        if model == PARAKEET {
            ui.label("Parakeet Ultra automatically detects 25 European languages, including English and Latvian. For other languages, enter a code above to use Whisper Base.");
        } else {
            ui.label(
                "Whisper Base runs offline for the selected language. Use auto for Parakeet Ultra.",
            );
        }
        ui.checkbox(&mut s.live_drafts, "Show live drafts while speaking")
            .on_hover_text("Refreshes provisional text on this device about once a second. Uses more processing power. Only final text is saved.");
    } else {
        ui.colored_label(
            egui::Color32::LIGHT_YELLOW,
            "Audio will be sent to this server. An empty URL selects OpenAI.",
        );
        let key = &mut providers.keys[2];
        if field(ui, "Base URL (with /v1)", &mut s.transcribe_base_url) {
            key.remove = false;
        }
        field(ui, "Model", &mut s.transcribe_model);
        let mut var = std::mem::take(&mut s.transcribe_api_key_env);
        key.show(ui, base_url(s), &mut var);
        s.transcribe_api_key_env = var;
        if let Err(e) = check_server(s, key.typed().is_some()) {
            ui.colored_label(egui::Color32::LIGHT_YELLOW, e.to_string());
        }
        ui.add(
            egui::Slider::new(&mut s.transcribe_timeout_seconds, 1.0..=120.)
                .text("Timeout (seconds)"),
        );
        ui.add(egui::Slider::new(&mut s.transcribe_max_retries, 0..=3).text("Retries"));
    }
    ui.collapsing("Speech detection & filtering", |ui| {
        ui.label("A pause starts transcription. The maximum limits uninterrupted speech.");
        ui.add(egui::Slider::new(&mut s.silence_duration, 0.1..=5.).text("Pause (seconds)"));
        ui.add(egui::Slider::new(&mut s.record_seconds, 3..=28).text("Max segment (seconds)"));
        ui.add(
            egui::Slider::new(&mut s.silence_threshold, 1.0..=32767.)
                .logarithmic(true)
                .text("Noise threshold (RMS)"),
        );
        ui.colored_label(MUTED, "Raise the threshold if background noise keeps pauses from registering. Lower it if quiet speech is missed.");
        ui.add(egui::Slider::new(&mut s.filter_min_chars, 1..=10).text("Minimum letters"));
        ui.label("Extra filter rules separated by commas or semicolons");
        field(ui, "Exact text", &mut s.filter_exact);
        field(ui, "Starts with", &mut s.filter_prefixes);
        field(ui, "Contains", &mut s.filter_contains);
        field(ui, "Regular expressions", &mut s.filter_regex);
    });
    ui.separator();
    ui.label(
        RichText::new("Optional insights")
            .strong()
            .size(17.)
            .color(ACCENT),
    );
    ui.label("Enabled features send transcript text and context to the selected provider.");
    if (s.llm_enabled && s.llm_api == codex::PROVIDER)
        || (s.answer_enabled && s.answer_api == codex::PROVIDER)
    {
        providers.detect(ui, &mut s.codex_path);
    }
    ui.checkbox(&mut s.llm_enabled, "Live checks");
    if s.llm_enabled {
        ui.push_id("checks", |ui| {
            provider(ui, s, false, providers);
            field(ui, "Context", &mut s.llm_context);
            ui.checkbox(&mut s.mood_enabled, "Estimate speaker mood");
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut s.fact_check_enabled, "Flag claims to review");
                scope(ui, "fact", &mut s.fact_check_applies_to);
            });
            let mut remove = None;
            for (i, c) in s.custom_checks.iter_mut().enumerate() {
                ui.push_id(i, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.checkbox(&mut c.enabled, "");
                        ui.add(egui::TextEdit::singleline(&mut c.name).desired_width(140.));
                        scope(ui, "target", &mut c.applies_to);
                        if ui.button("Remove").clicked() {
                            remove = Some(i);
                        }
                    });
                    field(ui, "Yes / no question", &mut c.prompt);
                });
            }
            if let Some(i) = remove {
                s.custom_checks.remove(i);
            }
            if ui.button("+ Add check").clicked() {
                s.custom_checks.push(Check {
                    name: "New check".into(),
                    applies_to: "everyone".into(),
                    ..Default::default()
                });
            }
        });
    }
    ui.checkbox(&mut s.answer_enabled, "AI answers to questions");
    ui.label(RichText::new("Off uses local transcript matches. When enabled, typed questions and meeting context go to the answer provider.").color(MUTED));
    if s.answer_enabled {
        ui.push_id("answers", |ui| {
            provider(ui, s, true, providers);
            field(ui, "Context", &mut s.answer_context);
            field(ui, "Instruction", &mut s.answer_prompt);
            ui.horizontal(|ui| {
                ui.label("Auto-answer");
                scope(ui, "answers", &mut s.answer_applies_to);
            });
        });
    }
    ui.separator();
    ui.label(RichText::new("Updates").strong().size(17.).color(ACCENT));
    ui.checkbox(&mut s.check_for_updates, "Check for updates on startup");
    ui.colored_label(MUTED, "After the first launch, check GitHub for new releases. Use … → Updates to check manually or install an update.");
    ui.colored_label(
        MUTED,
        concat!("Meeting Transcriptions v", env!("CARGO_PKG_VERSION")),
    );
    download
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Context, Event, Pos2, RawInput, Rect, vec2};

    #[test]
    fn codex_selection_in_a_narrow_window_only_changes_the_chosen_feature() {
        let ctx = Context::default();
        let models = serde_json::from_str(r#"[
            {"slug":"small","display_name":"Small","visibility":"list","supported_in_api":true,
             "default_reasoning_level":"low","supported_reasoning_levels":[{"effort":"low"},{"effort":"medium"}]},
            {"slug":"other","display_name":"Other","visibility":"list","supported_in_api":true,
             "supported_reasoning_levels":[{"effort":"high"}]}
        ]"#).unwrap();
        let mut providers = Providers {
            cli: Lookup::Loaded(Ok(codex::Installation {
                path: "codex".into(),
                version: "0.180.0".into(),
            })),
            cli_path: Some(String::new()),
            catalog: Lookup::Loaded(Ok(models)),
            ..Default::default()
        };
        let mut s = Settings {
            answer_api_key_env: "SERVER_KEY".into(),
            ..Default::default()
        };
        let mut draw = |s: &mut Settings, events| {
            let frame = ctx.run(
                RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(340., 440.))),
                    events,
                    ..Default::default()
                },
                |ctx| {
                    egui::CentralPanel::default()
                        .show(ctx, |ui| provider(ui, s, true, &mut providers));
                },
            );
            frame
                .shapes
                .into_iter()
                .filter_map(|shape| {
                    if let egui::Shape::Text(t) = shape.shape {
                        Some((
                            t.galley.text().to_owned(),
                            t.visual_bounding_rect().center(),
                        ))
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>()
        };
        let mut click = |s: &mut Settings, label: &str| {
            let labels = draw(s, vec![]);
            let pos = labels
                .iter()
                .find(|(t, _)| t == label)
                .unwrap_or_else(|| panic!("{label} missing from {labels:?}"))
                .1;
            let button = |pressed| Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Default::default(),
            };
            draw(
                s,
                vec![Event::PointerMoved(pos), button(true), button(false)],
            )
        };
        let labels = click(&mut s, "Codex CLI");
        assert!(
            !labels
                .iter()
                .any(|(t, _)| matches!(t.as_str(), "Server URL" | "API key"))
        );
        assert!(s.answer_base_url.is_empty() && s.answer_api_key_env.is_empty());
        click(&mut s, "Codex default");
        click(&mut s, "Small");
        click(&mut s, "Default (low)");
        click(&mut s, "medium");
        let saved: Settings = serde_json::from_slice(&serde_json::to_vec(&s).unwrap()).unwrap();
        assert_eq!(saved.answer_api, "codex");
        assert_eq!(saved.answer_model, "small");
        assert_eq!(saved.answer_reasoning_effort, "medium");
        assert_eq!(saved.llm_api, "ollama");
        assert!(saved.llm_reasoning_effort.is_empty());
        click(&mut s, "Small");
        click(&mut s, "Other");
        assert_eq!(s.answer_model, "other");
        assert!(s.answer_reasoning_effort.is_empty());
    }
}
