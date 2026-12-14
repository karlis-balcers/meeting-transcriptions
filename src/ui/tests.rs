use super::*;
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
fn long_transcript_follows_latest_then_jumps_back_to_a_quote() {
    let ctx = Context::default();
    configure(&ctx);
    let mut app = App::new(true, None);
    wait(&mut app, |a| !a.view.lines.is_empty());
    for id in 1..=250 {
        app.view.line(Line {
            id,
            name: "Someone with a particularly long name that needs truncating".into(),
            at: id as f64,
            text: format!("Line number {id}"),
            ..Default::default()
        });
    }
    for _ in 0..3 {
        render(&mut app, &ctx, vec![]);
    }
    let labels = render(&mut app, &ctx, vec![]);
    assert!(labels.iter().any(|l| l == "Line number 250"), "{labels:?}");
    app.view.locate = Some(54);
    for _ in 0..3 {
        render(&mut app, &ctx, vec![]);
    }
    let labels = render(&mut app, &ctx, vec![]);
    assert!(labels.iter().any(|l| l == "Line number 54"), "{labels:?}");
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
