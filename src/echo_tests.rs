use super::*;
use crate::{audio::FRAME, speech::RATE};

fn duplex(render: &[f32], mic: &[f32], enabled: bool) -> Vec<Clip> {
    let (tx, work) = bounded(32);
    let s = Settings {
        echo_cancellation: enabled,
        ..Default::default()
    };
    let (events, _) = unbounded();
    let mut active = Active {
        id: 1,
        tx,
        since: Instant::now(),
        gates: Default::default(),
        echo: enabled.then(Echo::new),
        speakers: ["Me".into(), "Remote".into()],
        title: String::new(),
        skipped: 0,
        reported: 0,
    };
    // Two 48 kHz playback callbacks for each 16 kHz microphone callback.
    // Swap order periodically to model independent device scheduling.
    for (i, (r, m)) in render
        .as_chunks::<FRAME>()
        .0
        .iter()
        .zip(mic.as_chunks::<FRAME>().0)
        .enumerate()
    {
        let expanded: Vec<_> = r.iter().flat_map(|x| [*x; 3]).collect();
        let push_mic = |a: &mut Active| a.push(MIC, RATE as u32, m, Instant::now(), &s).unwrap();
        if i % 3 == 0 {
            push_mic(&mut active);
        }
        for block in expanded.as_chunks::<{ FRAME * 3 / 2 }>().0 {
            active
                .push(SYSTEM, 48000, block, Instant::now(), &s)
                .unwrap();
        }
        if i % 3 != 0 {
            push_mic(&mut active);
        }
    }
    active.finish(&events, &s);
    work.try_iter()
        .filter_map(|msg| {
            if let Work::Audio(clip) = msg {
                Some(clip)
            } else {
                None
            }
        })
        .collect()
}

fn room(playback: &[f32], delay: usize) -> Vec<f32> {
    let sample = |i: usize, d: usize| i.checked_sub(delay + d).map_or(0., |t| playback[t]);
    (0..playback.len())
        .map(|i| 0.28 * sample(i, 0) + 0.085 * sample(i, 113) - 0.055 * sample(i, 237))
        .collect()
}

fn noise(seed: u32) -> Vec<f32> {
    let mut state = seed;
    (0..RATE * 4)
        .map(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state as f32 / u32::MAX as f32 - 0.5) * 0.3
        })
        .collect()
}

#[test]
fn suppresses_delayed_reflections_but_never_changes_playback() {
    let render = noise(42);
    for delay in [17, 683, 2345] {
        let mic = room(&render, delay);
        let off = duplex(&render, &mic, false);
        assert!(off.iter().any(|c| c.source == MIC));
        let on = duplex(&render, &mic, true);
        let system = |clips: Vec<Clip>| {
            clips
                .into_iter()
                .find(|c| c.source == SYSTEM)
                .unwrap()
                .samples
        };
        assert!(
            on.iter().all(|c| c.source != MIC),
            "unexpected mic clip at delay {delay}"
        );
        assert_eq!(system(off), system(on));
    }
}

#[test]
fn retains_independent_near_speech_during_playback() {
    let render = noise(11);
    let mut mic = room(&render, 811);
    let voice = noise(65);
    for i in RATE..(3 * RATE) {
        mic[i] += voice[i];
    }
    let clips = duplex(&render, &mic, true);
    let duration = clips
        .iter()
        .filter(|c| c.source == MIC)
        .map(|c| c.duration)
        .sum::<f64>();
    assert!((1.7..2.4).contains(&duration), "near duration {duration}");
}

#[test]
fn dry_mic_and_final_buffer_survive_silent_playback() {
    let mic = noise(10);
    let clips = duplex(&vec![0.; mic.len()], &mic, true);
    assert_eq!(clips.len(), 1);
    assert_eq!(clips[0].source, MIC);
    assert_eq!(clips[0].duration, 4.);
    let unfiltered = duplex(&vec![0.; mic.len()], &mic, false);
    assert!(clips[0].samples.ends_with(&unfiltered[0].samples));
}

#[test]
fn split_drains_odd_device_callbacks_without_loopback() {
    let (tx, work) = bounded(8);
    let s = Settings::default();
    let mut active = Active {
        id: 1,
        tx,
        since: Instant::now(),
        gates: Default::default(),
        echo: Some(Echo::new()),
        speakers: ["Me".into(), "Remote".into()],
        title: String::new(),
        skipped: 0,
        reported: 0,
    };
    for rate in [48000, 44100] {
        let data = vec![0.1; rate as usize / 10 + 512];
        for callback in data.chunks(512) {
            active
                .push(MIC, rate, callback, Instant::now(), &s)
                .unwrap();
        }
        active.split(&s).unwrap();
        let Work::Audio(clip) = work.try_recv().unwrap() else {
            panic!("missing speech")
        };
        assert_eq!(clip.duration, 0.12);
        active.split(&s).unwrap();
        assert!(work.is_empty());
    }
}

#[cfg(target_os = "macos")]
fn synthesize(text: &str, voice: &[&str]) -> Vec<f32> {
    use std::process::Command;
    let dir = tempfile::tempdir().unwrap();
    let aiff = dir.path().join("voice.aiff");
    let wav = dir.path().join("voice.wav");
    assert!(
        Command::new("say")
            .args(voice)
            .arg("-o")
            .arg(&aiff)
            .arg(text)
            .status()
            .unwrap()
            .success()
    );
    assert!(
        Command::new("afconvert")
            .args(["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"])
            .arg(aiff)
            .arg(&wav)
            .status()
            .unwrap()
            .success()
    );
    hound::WavReader::open(wav)
        .unwrap()
        .into_samples::<i16>()
        .map(|s| s.unwrap() as f32 / 32768.)
        .collect::<Vec<_>>()
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "uses macOS speech synthesis and the packaged Parakeet Ultra model"]
fn speech_overlap() {
    transcribe_cpp::disable_logging();
    let mut render = synthesize(
        "Today our team will review the project plan and meet again on Friday.",
        &[],
    );
    let voice = synthesize(
        "I can send you the budget numbers tomorrow morning.",
        &["-v", "Samantha"],
    );
    render.resize(RATE * 6, 0.);
    let echo = room(&render, 735);
    let model = crate::speech::PARAKEET;
    let speech = model
        .load(&Path::new("target/Resources").join(model.file))
        .unwrap();
    let s = Settings {
        languages: "en".into(),
        ..Default::default()
    };
    for (enabled, talk) in [(false, false), (true, false), (true, true)] {
        let mut mic = echo.clone();
        if talk {
            for (dst, x) in mic[RATE..].iter_mut().zip(&voice) {
                *dst += x * 0.68;
            }
        }
        let mut transcript = [String::new(), String::new()];
        for clip in duplex(&render, &mic, enabled) {
            let text = speech.recognize(&clip.samples, &s).unwrap();
            println!("filter {enabled}, talking {talk}, {}: {text}", clip.speaker);
            transcript[clip.source].push_str(&text.to_lowercase());
        }
        assert!(transcript[SYSTEM].contains("project plan"));
        assert_eq!(transcript[MIC].contains("project plan"), !enabled);
        if enabled && !talk {
            assert!(transcript[MIC].is_empty());
        }
        assert_eq!(transcript[MIC].contains("budget"), talk);
        assert_eq!(transcript[MIC].contains("tomorrow morning"), talk);
    }
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "uses macOS speech synthesis, simulated Teams polls and packaged Parakeet Ultra"]
fn teams_drafts_and_saved_turns() {
    transcribe_cpp::disable_logging();
    let dir = tempfile::tempdir().unwrap();
    let model = crate::speech::PARAKEET;
    let speech = model
        .load(&Path::new("target/Resources").join(model.file))
        .unwrap();
    let mut first = synthesize(
        "Today our team will review the project plan and meet again on Friday.",
        &[],
    );
    let second = synthesize(
        "I can send you the budget numbers tomorrow morning.",
        &["-v", "Samantha"],
    );
    first.resize(first.len().next_multiple_of(FRAME), 0.);
    let (events, rx) = unbounded();
    let engine = Engine {
        events,
        speech: Some(speech),
        settings: Arc::new(Settings {
            output_dir: dir.path().to_string_lossy().into(),
            live_drafts: true,
            mic: false,
            ..Default::default()
        }),
    };
    let (tx, frames) = unbounded();
    let active = engine.begin(1).unwrap();
    let since = active.since;
    let worker = std::thread::spawn(move || engine.capture(frames, active, false));
    let poll = |speaker: &str, at| {
        tx.send(Input::Speaker {
            name: speaker.into(),
            title: "Test".into(),
            in_meeting: true,
            at,
        })
        .unwrap();
    };
    let change = since + Duration::from_secs_f64(first.len() as f64 / RATE as f64);
    poll("First", since);
    tx.send(Input::Frame(SYSTEM, 0, RATE as u32, first, change))
        .unwrap();
    poll("First", change);
    let mut draft = false;
    let mut lines = vec![];
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match rx.recv_deadline(deadline).unwrap() {
            Event::Draft(1, SYSTEM, Some((speaker, text))) if !draft => {
                assert_eq!(speaker, "First");
                println!("Live draft: {text}");
                draft = true;
                let end = change + Duration::from_secs_f64(second.len() as f64 / RATE as f64);
                tx.send(Input::Frame(SYSTEM, 0, RATE as u32, second.clone(), end))
                    .unwrap();
                poll("Second", change + Duration::from_secs(1));
                tx.send(Input::Stop).unwrap();
            }
            Event::Draft(1, SYSTEM, None) => draft = false,
            Event::Line(1, line) => {
                assert!(!draft);
                println!("Final: {}", line.format());
                lines.push(line);
            }
            Event::Warning(_, msg) => panic!("{msg}"),
            Event::Done(1, result) => {
                let saved = std::fs::read_to_string(result.unwrap()).unwrap();
                assert_eq!(lines.len(), 2);
                for (line, name, phrase) in [
                    (&lines[0], "First", "project plan"),
                    (&lines[1], "Second", "budget numbers"),
                ] {
                    assert_eq!(line.name, name);
                    assert!(line.text.to_lowercase().contains(phrase));
                    assert_eq!(saved.matches(&line.format()).count(), 1);
                }
                break;
            }
            _ => {}
        }
    }
    worker.join().unwrap();
}
