use super::*;
use crate::keys;
fn wait(app: &mut App, condition: impl Fn(&App) -> bool) {
    let start = Instant::now();
    while !condition(app) {
        app.process();
        assert!(start.elapsed() < Duration::from_secs(5), "{}", app.error);
        thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn demo_repeated_reset_drops_stale_lines_and_drains_on_stop() {
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.lines.is_empty());
    for id in 2..=10 {
        app.pending = Some(id);
        app.send(Input::Reset(id));
        wait(&mut app, |a| a.view.id == id);
        app.events
            .0
            .send(Event::Line(
                id - 1,
                Line {
                    text: "stale".into(),
                    ..Line::default()
                },
            ))
            .unwrap();
        app.process();
        assert!(app.view.lines.iter().all(|l| l.text != "stale"));
        assert!(app.commands.is_some());
    }
    app.stop();
    wait(&mut app, |a| a.saving.is_empty());
    assert!(app.error.is_empty());
    assert_eq!(
        std::fs::read_dir(app.demo_dir.as_ref().unwrap())
            .unwrap()
            .flatten()
            .filter(|f| f.path().extension().is_some_and(|ext| ext == "md"))
            .count(),
        10
    );
}

#[test]
fn closing_offers_to_keep_recording_drain_or_quit_with_work_pending() {
    use eframe::App as _;
    use egui::{Event as UiEvent, ViewportEvent, ViewportId};

    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.lines.is_empty());
    let draw = |app: &mut App, events, close_requested| {
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                vec2(340., 210.),
            )),
            events,
            ..Default::default()
        };
        if close_requested {
            input
                .viewports
                .get_mut(&ViewportId::ROOT)
                .unwrap()
                .events
                .push(ViewportEvent::Close);
            // A native close during a drag must still reach the quit dialog.
            app.prepare_window(&mut input, true);
        }
        ctx.run(input, |ctx| {
            app.update(ctx, &mut eframe::Frame::_new_kittest())
        })
    };
    let click = |app: &mut App, label: &str| {
        let output = draw(app, vec![], false);
        let pos = output
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.galley.text() == label => {
                    let rect = t.visual_bounding_rect();
                    assert!(s.clip_rect.contains_rect(rect), "{label} is clipped");
                    Some(rect.center())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("Missing {label}"));
        let button = |pressed| UiEvent::PointerButton {
            pos,
            pressed,
            button: egui::PointerButton::Primary,
            modifiers: Default::default(),
        };
        draw(
            app,
            vec![UiEvent::PointerMoved(pos), button(true), button(false)],
            false,
        )
    };
    let has_command = |output: &egui::FullOutput, command| {
        output.viewport_output[&ViewportId::ROOT]
            .commands
            .contains(&command)
    };

    let output = draw(&mut app, vec![], true);
    assert!(has_command(&output, ViewportCommand::CancelClose));
    assert!(app.commands.is_some());
    click(&mut app, "Keep open");
    assert!(app.shutdown == Shutdown::Idle && app.commands.is_some());

    draw(&mut app, vec![], true);
    click(&mut app, "Finish and quit");
    assert!(app.shutdown == Shutdown::Finish);
    let mut output = draw(&mut app, vec![], false);
    assert!(app.commands.is_none());
    // A frame can lay out twice, so a fast save may already close the window.
    if app.shutdown != Shutdown::Quit {
        wait(&mut app, |a| a.saving.is_empty());
        output = draw(&mut app, vec![], false);
    }
    assert!(has_command(&output, ViewportCommand::Close));

    app.shutdown = Shutdown::Idle;
    app.saving.insert(app.view.id);
    draw(&mut app, vec![], true);
    let output = click(&mut app, "Quit now");
    assert!(has_command(&output, ViewportCommand::Close));
    assert!(app.saving.contains(&app.view.id));
    let output = draw(&mut app, vec![], true);
    assert!(!has_command(&output, ViewportCommand::CancelClose));
}

fn render(app: &mut App, ctx: &Context, events: Vec<egui::Event>) -> Vec<String> {
    let area = egui::Rect::from_min_size(egui::Pos2::ZERO, vec2(340., 210.));
    let out = ctx.run(
        egui::RawInput {
            screen_rect: Some(area),
            events,
            ..Default::default()
        },
        |ctx| app.draw(ctx),
    );
    visible_text(out, area)
}

fn visible_text(out: egui::FullOutput, area: egui::Rect) -> Vec<String> {
    out.shapes
        .into_iter()
        .filter_map(|s| {
            if let egui::Shape::Text(t) = s.shape {
                let r = t.visual_bounding_rect();
                if s.clip_rect.intersects(r) && area.intersects(r) {
                    let text = t.galley.text().to_owned();
                    assert!(
                        r.right() <= area.right() + 1.,
                        "Horizontal overflow for {text} at {r:?}"
                    );
                    return Some(text);
                }
            }
            None
        })
        .collect()
}

fn press(key: egui::Key, modifiers: egui::Modifiers) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    }
}

#[test]
fn minimum_window_keeps_controls_and_keyboard_questions_usable() {
    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.lines.is_empty());
    app.view.duration = 3605;
    app.view.demo = false;
    let labels = render(&mut app, &ctx, vec![]);
    for text in [
        "Live",
        "1:00:05",
        "■  Stop",
        "Transcript",
        "Questions",
        "Details",
    ] {
        assert!(labels.iter().any(|l| l == text), "{labels:?}");
    }
    assert!(app.view.stats.is_none());
    app.view.line(Line {
        id: 1,
        name: "Robin".into(),
        at: 2.,
        text: "Testing starts tomorrow.".into(),
        ..Default::default()
    });
    let labels = render(
        &mut app,
        &ctx,
        vec![press(egui::Key::K, egui::Modifiers::COMMAND)],
    );
    assert_eq!(app.view.tab, Tab::Questions);
    assert!(labels.iter().any(|l| l == "Ask"), "{labels:?}");
    render(
        &mut app,
        &ctx,
        vec![egui::Event::Text("When is testing?".into())],
    );
    render(
        &mut app,
        &ctx,
        vec![press(egui::Key::Enter, egui::Modifiers::NONE)],
    );
    let manual = app.view.questions.last().unwrap();
    assert_eq!(manual.line, None);
    assert_eq!(manual.excerpt, Some(1));
    assert!(app.view.input.is_empty());
    assert_eq!(app.view.lines.len(), 2);
    render(
        &mut app,
        &ctx,
        vec![press(egui::Key::Escape, egui::Modifiers::NONE)],
    );
    assert_eq!(app.view.tab, Tab::Transcript);
    app.view.tab = Tab::Details;
    render(&mut app, &ctx, vec![]);
    assert!(app.view.stats.is_none());
    app.stop();
    wait(&mut app, |a| a.saving.is_empty());
    let labels = render(&mut app, &ctx, vec![]);
    assert!(labels.iter().any(|l| l == "Stats"), "{labels:?}");
    assert!(app.view.stats.is_some());
    app.draft = Some(Settings::default());
    let labels = render(&mut app, &ctx, vec![]);
    assert!(labels.iter().any(|l| l == "Save"), "{labels:?}");
    let file = std::fs::read_to_string(app.view.path.as_ref().unwrap()).unwrap();
    assert!(!file.contains("When is testing?"));
}

#[test]
fn reconnecting_status_is_temporary_and_keeps_stop_visible() {
    use audio::Route::{Fallback, Reconnecting, Selected};
    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.lines.is_empty());
    app.view.demo = false;
    app.view.start = Some(Instant::now() - Duration::from_secs(3600));
    let id = app.view.id;
    let tx = app.events.0.clone();
    tx.send(Event::Routes(id, [Selected, Reconnecting]))
        .unwrap();
    tx.send(Event::Routes(id - 1, [Selected, Selected]))
        .unwrap();
    app.process();
    let labels = render(&mut app, &ctx, vec![]);
    assert!(labels.iter().any(|label| label == "Retrying"));
    assert!(labels.iter().any(|label| label.contains("Stop")));
    tx.send(Event::Routes(id, [Selected, Fallback])).unwrap();
    app.process();
    app.view.tab = Tab::Details;
    let labels = window_frame(&mut app, &ctx, vec2(460., 440.), false);
    assert!(
        labels
            .iter()
            .any(|label| label == "System default (temporary)")
    );
    tx.send(Event::Routes(id, [Selected, Selected])).unwrap();
    app.process();
    let labels = render(&mut app, &ctx, vec![]);
    assert!(labels.iter().any(|label| label == "Live"));
    assert!(app.commands.is_some() && app.error.is_empty());
    app.stop();
    wait(&mut app, |a| a.saving.is_empty());
}

#[test]
fn drafts_replace_each_other_and_question_fragments_stay_together() {
    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.lines.is_empty());
    app.stop();
    wait(&mut app, |a| a.saving.is_empty());
    app.view.lines.clear();
    app.view.questions.clear();
    let tx = app.events.0.clone();
    let id = app.view.id;
    for (session, text) in [
        (id, "Can we meat?"),
        (id, "Can we meet?"),
        (id - 1, "Stale"),
    ] {
        tx.send(Event::Draft(
            session,
            audio::SYSTEM,
            Some(("A".into(), text.into())),
        ))
        .unwrap();
        app.process();
    }
    let labels = render(&mut app, &ctx, vec![]);
    assert!(
        labels.iter().any(|label| label == "Can we meet?"),
        "{labels:?}"
    );
    assert!(app.view.lines.is_empty() && app.view.questions.is_empty());
    assert!(store::transcript_text(&app.view.lines, "\n").is_empty());

    tx.send(Event::Draft(id, audio::SYSTEM, None)).unwrap();
    for (i, text) in ["Can we meet", "today?"].into_iter().enumerate() {
        tx.send(Event::Line(
            id,
            Line {
                id: i,
                name: "A".into(),
                at: i as f64,
                duration: 0.9,
                text: text.into(),
                ..Default::default()
            },
        ))
        .unwrap();
    }
    app.process();
    let labels = render(&mut app, &ctx, vec![]);
    assert!(
        labels.iter().any(|label| label == "Can we meet today?"),
        "{labels:?}"
    );
    assert!(app.view.drafts.iter().all(Option::is_none));
}

fn window_frame(app: &mut App, ctx: &Context, size: Vec2, moving: bool) -> Vec<String> {
    use eframe::App as _;
    let mut input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
        ..Default::default()
    };
    app.prepare_window(&mut input, moving);
    let out = ctx.run(input, |ctx| {
        app.update(ctx, &mut eframe::Frame::_new_kittest())
    });
    if moving {
        assert!(
            out.viewport_output[&egui::ViewportId::ROOT].repaint_delay < Duration::from_secs(1)
        );
    }
    visible_text(out, ctx.content_rect())
}

#[test]
fn native_move_and_resize_defer_live_updates_until_release() {
    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.lines.is_empty());
    let initial = vec2(460., 440.);
    let final_size = vec2(610., 350.);
    let before = window_frame(&mut app, &ctx, initial, false);
    let width = app.view.width;
    let id = app.view.id;
    app.events
        .0
        .send(Event::Line(
            id,
            Line {
                id: 500,
                name: "Robin".into(),
                at: 500.,
                text: "Arrived while dragging.".into(),
                ..Default::default()
            },
        ))
        .unwrap();
    app.events
        .0
        .send(Event::Draft(
            id,
            audio::SYSTEM,
            Some(("Robin".into(), "Next thought".into())),
        ))
        .unwrap();
    for size in [initial, vec2(340., 210.), final_size] {
        assert_eq!(window_frame(&mut app, &ctx, size, true), before);
        assert_eq!(app.view.width, width);
        assert!(app.commands.is_some());
    }
    let after = window_frame(&mut app, &ctx, final_size, false);
    assert!(app.view.width > width);
    assert!(after.iter().any(|s| s == "Arrived while dragging."));
    assert!(after.iter().any(|s| s == "Next thought"));
    app.stop();
    wait(&mut app, |a| a.saving.is_empty());
}

#[test]
fn long_transcript_keeps_latest_or_selected_quote_visible_across_resizes() {
    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.lines.is_empty());
    for id in 1..=250 {
        app.view.line(Line {
            id,
            name: "Someone with a particularly long name that needs truncating".into(),
            at: id as f64,
            text: format!("Line number {id} with enough text to wrap at narrow widths."),
            ..Default::default()
        });
    }
    let check = |app: &mut App, size, moving, number| {
        let labels = window_frame(app, &ctx, size, moving);
        let expected = format!("Line number {number} ");
        assert!(
            labels.iter().any(|l| l.starts_with(&expected)),
            "{labels:?}"
        );
    };
    let narrow = vec2(340., 210.);
    let wide = vec2(700., 420.);
    check(&mut app, narrow, false, 250);
    check(&mut app, wide, true, 250);
    check(&mut app, wide, false, 250);
    app.view.locate = Some(54);
    check(&mut app, wide, false, 54);
    check(&mut app, narrow, true, 54);
    check(&mut app, narrow, false, 54);
    check(&mut app, wide, true, 54);
    check(&mut app, wide, false, 54);
    app.stop();
    wait(&mut app, |a| a.saving.is_empty());
}

#[test]
fn late_answers_do_not_cross_resets_or_overwrite_typed_questions() {
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.questions.is_empty());
    app.view.input = "My private question".into();
    app.ask();
    app.pending = Some(2);
    app.send(Input::Reset(2));
    wait(&mut app, |a| a.view.id == 2 && !a.view.questions.is_empty());
    assert_eq!(app.view.tab, Tab::Transcript);
    assert_eq!(app.view.questions.len(), 1);
    app.events
        .0
        .send(Event::Answer(1, 0, Some(Ok("old".into()))))
        .unwrap();
    app.background
        .0
        .send(Background::Answer(1, 0, Ok("old".into())))
        .unwrap();
    app.process();
    assert!(matches!(app.view.questions[0].reply, Reply::Local));
    app.stop();
    wait(&mut app, |a| a.saving.is_empty());
    app.events
        .0
        .send(Event::Answer(2, 0, Some(Ok("new".into()))))
        .unwrap();
    app.process();
    assert!(matches!(&app.view.questions[0].reply, Reply::Suggested(t) if t=="new"));
}

#[test]
fn minimized_demo_keeps_saving_and_limits_meter_events() {
    let mut app = App::new(true, None);
    // Leave the entire UI event queue unread, as on a hidden native window.
    thread::sleep(Duration::from_millis(850));
    assert!(app.events.1.len() <= 5, "meters accumulated while hidden");
    app.process();
    wait(&mut app, |a| !a.view.lines.is_empty());
    assert!(app.commands.is_some());
    let saved = std::fs::read_to_string(app.view.path.as_ref().unwrap()).unwrap();
    assert!(saved.contains("new reporting view"));
    app.stop();
    wait(&mut app, |a| a.saving.is_empty());
}

#[test]
fn setup_names_the_local_model_and_ignores_stale_loads() {
    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.lines.is_empty());
    app.stop();
    wait(&mut app, |a| a.saving.is_empty());
    app.view = View::default();
    for (language, name) in [("lv", "Parakeet Ultra"), ("ja", "Whisper Base")] {
        app.settings.languages = language.into();
        let labels = render(&mut app, &ctx, vec![]);
        assert!(
            labels.iter().any(|label| label.contains(name)),
            "{labels:?}"
        );
        assert!(!app.ready());
    }
    // Nothing is downloaded until the user asks for it.
    app.settings.languages = "auto".into();
    let labels = render(&mut app, &ctx, vec![]);
    for label in ["Download Parakeet Ultra · 740 MB", "Set up transcription"] {
        assert!(labels.iter().any(|s| s == label), "{labels:?}");
    }
    assert!(app.downloading.is_none() && !app.loading);
    let tx = app.background.0.clone();
    let start = |app: &mut App| {
        app.downloading = Some(ModelDownload {
            model: speech::PARAKEET,
            percent: 0,
            _active: Arc::new(()),
        });
    };
    start(&mut app);
    tx.send(Background::Progress(speech::PARAKEET, 40)).unwrap();
    app.process();
    let labels = render(&mut app, &ctx, vec![]);
    for label in ["Downloading speech model…", "40%", "Cancel download"] {
        assert!(labels.iter().any(|s| s == label), "{labels:?}");
    }
    // Late progress must not bring back a cancelled download.
    app.downloading = None;
    tx.send(Background::Progress(speech::PARAKEET, 41)).unwrap();
    app.process();
    assert!(app.downloading.is_none() && app.error.is_empty());
    start(&mut app);
    tx.send(Background::Downloaded(
        speech::PARAKEET,
        Err(anyhow::anyhow!("No connection")),
    ))
    .unwrap();
    app.process();
    assert!(app.downloading.is_none());
    assert!(app.error.contains("No connection"));
    app.error.clear();

    app.settings.transcribe_api = "openai".into();
    app.loading = true;
    app.background
        .0
        .send(Background::Model(
            speech::PARAKEET,
            Err(anyhow::anyhow!("stale")),
        ))
        .unwrap();
    app.process();
    assert!(app.ready() && app.error.is_empty() && !app.loading);
}

#[test]
fn setup_offers_a_server_instead_of_the_download_and_settings_offer_both() {
    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.lines.is_empty());
    app.stop();
    wait(&mut app, |a| a.saving.is_empty());
    app.view = View::default();
    app.settings.output_dir = if cfg!(windows) {
        r"X:\Transcripts"
    } else {
        "/transcripts"
    }
    .into();
    let size = vec2(460., 440.);
    let has = |labels: &[String], text: &str| labels.iter().any(|label| label == text);
    let paste = |text: &str| egui::Event::Paste(text.into());
    let click_and = |app: &mut App, label: &str, then: Vec<egui::Event>| {
        let area = egui::Rect::from_min_size(egui::Pos2::ZERO, size);
        let run = |app: &mut App, events| {
            let input = egui::RawInput {
                screen_rect: Some(area),
                events,
                ..Default::default()
            };
            ctx.run(input, |ctx| app.draw(ctx))
        };
        let pos = run(app, vec![])
            .shapes
            .iter()
            .find_map(|s| match &s.shape {
                egui::Shape::Text(t) if t.galley.text() == label => {
                    Some(t.visual_bounding_rect().center())
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("Missing {label}"));
        let button = |pressed| egui::Event::PointerButton {
            pos,
            pressed,
            button: egui::PointerButton::Primary,
            modifiers: Default::default(),
        };
        run(
            app,
            vec![egui::Event::PointerMoved(pos), button(true), button(false)],
        );
        run(app, then);
    };
    let click = |app: &mut App, label: &str| click_and(app, label, vec![]);
    click(&mut app, "Use an API key or your own server");
    assert_eq!(app.draft.as_ref().unwrap().transcribe_api, "openai");
    assert!(app.settings.local(), "nothing changes before Save");
    // Scrolling to the section takes effect over the next few frames.
    for _ in 0..4 {
        window_frame(&mut app, &ctx, size, false);
    }
    let labels = window_frame(&mut app, &ctx, size, false);
    for label in ["Transcription", "Base URL (with /v1)"] {
        assert!(has(&labels, label), "{labels:?}");
    }
    let url = "https://setup.invalid/v1";
    app.draft.as_mut().unwrap().transcribe_base_url = url.into();
    let hint = "Paste a key if the server needs one";
    click_and(&mut app, hint, vec![paste("setup-key")]);
    let labels = window_frame(&mut app, &ctx, size, false);
    assert!(
        labels
            .iter()
            .any(|l| l.contains("Only https://setup.invalid"))
    );
    assert!(!labels.iter().any(|l| l.contains("setup-key")), "hidden");
    assert!(!keys::saved("https://setup.invalid"), "not before Save");
    let draft = app.draft.clone().unwrap();
    assert!(app.save_keys(&draft));
    let key = keys::read("https://setup.invalid").unwrap();
    assert_eq!(key.as_deref(), Some("setup-key"));
    let file = serde_json::to_string(&draft).unwrap();
    assert!(!file.contains("setup-key"));
    click(&mut app, "Remove key");
    let labels = window_frame(&mut app, &ctx, size, false);
    assert!(has(&labels, "Keep key") && keys::saved("https://setup.invalid"));
    assert!(app.save_keys(&draft));
    assert!(!keys::saved("https://setup.invalid"));
    click_and(&mut app, hint, vec![paste("not a key")]);
    assert!(!app.save_keys(&draft) && !app.error.contains("not a key"));
    app.error.clear();
    app.providers.set_model_missing(speech::PARAKEET);
    click(&mut app, "On device");
    let labels = window_frame(&mut app, &ctx, size, false);
    assert!(
        has(&labels, "Download Parakeet Ultra · 740 MB"),
        "{labels:?}"
    );
    app.downloading = Some(ModelDownload {
        model: speech::PARAKEET,
        percent: 12,
        _active: Arc::new(()),
    });
    let labels = window_frame(&mut app, &ctx, size, false);
    assert!(has(&labels, "12%"), "{labels:?}");

    // A server without its key is not ready, and leads back to Settings.
    app.downloading = None;
    app.draft = None;
    app.settings.transcribe_api = "openai".into();
    app.settings.transcribe_base_url = "https://ready.invalid".into();
    app.settings.transcribe_api_key_env = "MISSING_KEY_VARIABLE".into();
    let labels = window_frame(&mut app, &ctx, size, false);
    assert!(!has(&labels, "Start recording"), "{labels:?}");
    click(&mut app, "Open transcription settings");
    assert_eq!(app.draft.as_ref().unwrap().transcribe_api, "openai");
    app.draft = None;
    keys::save("https://ready.invalid", "key").unwrap();
    let labels = window_frame(&mut app, &ctx, size, false);
    assert!(has(&labels, "Start recording"), "{labels:?}");
}

#[test]
fn long_errors_wrap_in_the_minimum_window() {
    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::new(true, None);
    app.error = "Parakeet Ultra was not downloaded. Check your connection and try again.".into();
    let input = || egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            vec2(340., 210.),
        )),
        ..Default::default()
    };
    let _ = ctx.run(input(), |ctx| app.draw(ctx));
    let output = ctx.run(input(), |ctx| app.draw(ctx));
    let right = output.shapes.iter().find_map(|s| match &s.shape {
        egui::Shape::Text(t) if t.galley.text() == app.error => {
            Some(t.visual_bounding_rect().right())
        }
        _ => None,
    });
    assert!(right.unwrap() <= 340., "{right:?}");
}

#[test]
fn updates_stay_out_of_meetings_and_work_in_the_minimum_window() {
    use update_screen::Status;

    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.lines.is_empty());
    assert!(matches!(app.update, Status::Idle));
    app.update = Status::Available(crate::updates::tests::sample());
    let labels = render(&mut app, &ctx, vec![]);
    assert!(!app.can_install());
    assert!(!labels.iter().any(|s| s.contains("Update available")));
    app.stop();
    assert!(!app.can_install());
    wait(&mut app, |a| a.saving.is_empty());
    assert!(app.can_install());
    let labels = render(&mut app, &ctx, vec![]);
    assert!(labels.iter().any(|s| s.contains("Update available")));
    assert!(labels.iter().any(|s| s == "Stats"));
    app.view = View::default();
    app.settings.transcribe_api = "openai".into();
    // One server has no key yet, and the other needs none.
    for (var, button) in [
        ("MISSING_KEY_VARIABLE", "Open transcription settings"),
        ("", "Start recording"),
    ] {
        app.settings.transcribe_base_url = "https://minimum.invalid".into();
        app.settings.transcribe_api_key_env = var.into();
        let labels = render(&mut app, &ctx, vec![]);
        for label in [button, "Later", "Settings"] {
            assert!(labels.iter().any(|s| s == label), "{labels:?}");
        }
    }
    app.updates_open = true;
    app.update = Status::Downloading(crate::updates::tests::finished_download());
    app.process();
    assert!(matches!(app.update, Status::Ready(_)));
    let labels = render(&mut app, &ctx, vec![]);
    assert!(
        labels.iter().any(|s| s == "Restart and install"),
        "{labels:?}"
    );
    app.update = Status::Failed("Could not reach GitHub.".into());
    let labels = render(&mut app, &ctx, vec![]);
    assert!(labels.iter().any(|s| s == "Check GitHub for updates"));
    assert!(app.error.is_empty());
    app.update = Status::Installing;
    let escape = || vec![press(egui::Key::Escape, egui::Modifiers::NONE)];
    render(&mut app, &ctx, escape());
    assert!(app.updates_open);
    app.update = Status::Idle;
    render(&mut app, &ctx, escape());
    assert!(!app.updates_open);
}
