use crate::{
    settings::{Check, Settings},
    ui::{ACCENT, MUTED},
};
use eframe::egui::{self, RichText, Ui};

fn field(ui: &mut Ui, label: &str, value: &mut String) {
    if ui.available_width() < 380. {
        ui.label(label);
        ui.add(egui::TextEdit::singleline(value).desired_width(ui.available_width()));
        return;
    }
    ui.horizontal(|ui| {
        ui.add_sized(
            [142., 24.],
            egui::Label::new(label).halign(egui::Align::LEFT),
        );
        ui.add(egui::TextEdit::singleline(value).desired_width(ui.available_width()));
    });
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

fn server(ui: &mut Ui, s: &mut Settings, answer: bool) {
    let (api, url, model, key) = if answer {
        (
            &mut s.answer_api,
            &mut s.answer_base_url,
            &mut s.answer_model,
            &mut s.answer_api_key_env,
        )
    } else {
        (
            &mut s.llm_api,
            &mut s.llm_base_url,
            &mut s.llm_model,
            &mut s.llm_api_key_env,
        )
    };
    ui.horizontal_wrapped(|ui| {
        for (value, label, base) in [
            ("ollama", "Ollama", "http://127.0.0.1:11434"),
            ("openai", "OpenAI compatible", "http://127.0.0.1:8080/v1"),
            ("laya", "Laya", "http://127.0.0.1:8765"),
        ] {
            if answer && value == "laya" {
                continue;
            }
            if ui.selectable_value(api, value.into(), label).changed() {
                *url = base.into();
                key.clear();
            }
        }
    });
    field(ui, "Server URL", url);
    if api != "laya" {
        field(ui, "Model", model);
    }
    field(ui, "Key variable", key);
}

pub fn show(ui: &mut Ui, s: &mut Settings) {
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
    ui.label(
        RichText::new("Transcription")
            .strong()
            .size(17.)
            .color(ACCENT),
    );
    ui.horizontal(|ui| {
        ui.selectable_value(&mut s.transcribe_api, "local".into(), "Local Whisper");
        ui.selectable_value(&mut s.transcribe_api, "openai".into(), "OpenAI compatible");
    });
    if s.local() {
        ui.label("Multilingual Whisper Base runs on this computer. No key required.");
    } else {
        ui.colored_label(
            egui::Color32::LIGHT_YELLOW,
            "Audio will be sent to this server. An empty URL selects OpenAI.",
        );
        field(ui, "Base URL (with /v1)", &mut s.transcribe_base_url);
        field(ui, "Model", &mut s.transcribe_model);
        field(ui, "Key variable", &mut s.transcribe_api_key_env);
        ui.label(
            "Enter an environment variable name. Leave blank for a server without authentication.",
        );
        ui.add(
            egui::Slider::new(&mut s.transcribe_timeout_seconds, 1.0..=120.)
                .text("Timeout (seconds)"),
        );
        ui.add(egui::Slider::new(&mut s.transcribe_max_retries, 0..=3).text("Retries"));
    }
    ui.collapsing("Speech detection & filtering", |ui| {
        ui.add(egui::Slider::new(&mut s.record_seconds, 3..=28).text("Max segment (seconds)"));
        ui.add(egui::Slider::new(&mut s.silence_duration, 0.1..=5.).text("Silence (seconds)"));
        ui.add(
            egui::Slider::new(&mut s.silence_threshold, 1.0..=32767.)
                .logarithmic(true)
                .text("Noise threshold (RMS)"),
        );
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
    ui.label("Enabled features send transcript text and context to the configured servers. Start those services separately.");
    ui.checkbox(&mut s.llm_enabled, "Live checks");
    if s.llm_enabled {
        ui.push_id("checks", |ui| {
            server(ui, s, false);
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
    ui.label(RichText::new("Off uses local transcript matches. When enabled, typed questions and meeting context go to the answer server.").color(MUTED));
    if s.answer_enabled {
        ui.push_id("answers", |ui| {
            server(ui, s, true);
            field(ui, "Context", &mut s.answer_context);
            field(ui, "Instruction", &mut s.answer_prompt);
            ui.horizontal(|ui| {
                ui.label("Auto-answer");
                scope(ui, "answers", &mut s.answer_applies_to);
            });
        });
    }
}
