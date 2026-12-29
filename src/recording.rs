use crate::{
    audio::{self, Clip, Gate, Input, MIC, Route, SYSTEM},
    echo::{Echo, TAIL},
    insights,
    settings::Settings,
    speech::{Filter, RATE, Speech},
    store::{Line, Transcript},
};
use anyhow::{Context, Result, bail};
use chrono::Local;
use crossbeam_channel::{Receiver, Sender, TrySendError, bounded, select, unbounded};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

pub enum Event {
    Started(u64, PathBuf),
    Routes(u64, [Route; 2]),
    Levels(u64, [f32; 2], String),
    Transcribing(u64, bool),
    Draft(u64, usize, Option<(String, String)>),
    Line(u64, Line),
    Rename(u64, String, String),
    Answer(u64, usize, Option<Result<String>>),
    Warning(u64, String),
    Stopped(u64),
    Done(u64, Result<PathBuf>),
}

enum Work {
    Audio(Clip),
    Draft(usize, String, Vec<f32>),
    Text(Line),
    Rename(String, String),
    Finish(f64, String, usize),
}

const MAX_CONCURRENT_ANSWERS: usize = 4;

#[derive(Clone)]
struct Engine {
    settings: Arc<Settings>,
    speech: Option<Speech>,
    events: Sender<Event>,
}

pub fn start(
    id: u64,
    s: Settings,
    local: Option<Speech>,
    demo: bool,
    events: Sender<Event>,
) -> Sender<Input> {
    let (tx, rx) = unbounded();
    let callback = tx.clone();
    thread::spawn(move || {
        let (_keep, stop) = bounded::<()>(0);
        let start = || -> Result<_> {
            s.validate()?;
            Filter::new(&s)?;
            let speech = if demo {
                None
            } else if s.local() {
                Some(local.context("Load the local speech model first.")?)
            } else {
                Some(Speech::server(&s)?)
            };
            let engine = Engine {
                settings: Arc::new(s),
                speech,
                events: events.clone(),
            };
            if !demo {
                audio::open(&engine.settings, &callback, &stop)?;
            }
            let active = engine.begin(id)?;
            Ok((engine, active))
        };
        match start() {
            Err(e) => {
                let _ = events.send(Event::Done(id, Err(e)));
            }
            Ok((engine, active)) => {
                #[cfg(windows)]
                if !demo
                    && engine.settings.system
                    && (engine.settings.webex_speaker_detection
                        || !engine.settings.teams_window_name.is_empty())
                {
                    crate::speakers::watch(
                        callback,
                        stop,
                        engine.settings.teams_window_name.clone(),
                        engine.settings.webex_speaker_detection,
                    );
                }
                engine.capture(rx, active, demo);
            }
        }
    });
    tx
}

struct Active {
    id: u64,
    tx: Sender<Work>,
    since: Instant,
    gates: [Gate; 2],
    echo: Option<Echo>,
    speakers: [String; 2],
    title: String,
    // Clips dropped because recognition was too far behind, and how many of
    // them the user has been told about.
    skipped: usize,
    reported: usize,
}
impl Active {
    fn push(
        &mut self,
        src: usize,
        rate: u32,
        data: &[f32],
        at: Instant,
        s: &Settings,
    ) -> Result<()> {
        let mut result = Ok(());
        let echo = &mut self.echo;
        let delay = if src == MIC && echo.is_some() {
            TAIL as f64 / RATE as f64
        } else {
            0.
        };
        self.gates[src].push(
            data,
            rate,
            at.saturating_duration_since(self.since).as_secs_f64() - delay,
            s,
            |frame| {
                if let Some(echo) = echo {
                    if src == SYSTEM {
                        echo.render(frame);
                    } else {
                        echo.capture(frame);
                    }
                }
            },
            |g| {
                if let Some(clip) = g.flush(src, &self.speakers[src])
                    && result.is_ok()
                {
                    result = enqueue(&self.tx, &mut self.skipped, clip);
                }
            },
        );
        result
    }

    fn drain_mic(&mut self, s: &Settings) {
        if let Some(echo) = &mut self.echo {
            self.gates[MIC].drain(self.since.elapsed().as_secs_f64(), s, TAIL, |frame| {
                echo.capture(frame)
            });
        }
    }

    fn flush_mic(&mut self, s: &Settings) -> Result<()> {
        self.drain_mic(s);
        self.flush(MIC)
    }

    fn change_device(&mut self, src: usize, s: &Settings) -> Result<()> {
        // Drain the old echo path even for a playback change, but keep the
        // unaffected source's speech and the meeting's speaker tracking.
        if self.echo.is_some() {
            self.drain_mic(s);
            self.echo = Some(Echo::new());
        }
        if src == SYSTEM {
            self.release_playback(f64::INFINITY, s)?;
        }
        if src == SYSTEM || self.echo.is_none() {
            self.gates[src].drain(self.since.elapsed().as_secs_f64(), s, 0, |_| {});
        }
        self.flush(src)?;
        // A new sample rate cannot inherit fractional resampler state.
        let hold = self.gates[src].hold_for_speaker;
        self.gates[src] = Gate::default();
        self.gates[src].hold_for_speaker = hold;
        Ok(())
    }

    fn flush(&mut self, source: usize) -> Result<()> {
        if let Some(clip) = self.gates[source].flush(source, &self.speakers[source]) {
            enqueue(&self.tx, &mut self.skipped, clip)?;
        }
        Ok(())
    }

    fn release_playback(&mut self, through: f64, s: &Settings) -> Result<()> {
        let mut result = Ok(());
        self.gates[SYSTEM].release_held(through, s, |gate| {
            if let Some(clip) = gate.flush(SYSTEM, &self.speakers[SYSTEM])
                && result.is_ok()
            {
                result = enqueue(&self.tx, &mut self.skipped, clip);
            }
        });
        result
    }

    #[cfg(any(windows, test))]
    fn meeting_speaker(
        &mut self,
        name: String,
        title: String,
        in_meeting: bool,
        at: Instant,
        s: &Settings,
    ) -> Result<()> {
        let named = !name.is_empty();
        let next = if named {
            name
        } else {
            s.remote_speaker_name.clone()
        };
        let new_meeting = !title.is_empty() && title != self.title;
        let changed = self.speakers[SYSTEM] != next;
        let through = if new_meeting || !in_meeting || (changed && !named) {
            // Losing a highlight doesn't identify a new speaker in prior audio.
            f64::INFINITY
        } else {
            let observed = at.saturating_duration_since(self.since).as_secs_f64();
            self.gates[SYSTEM].speaker_boundary(observed, changed, s)
        };
        self.release_playback(through, s)?;
        if changed || new_meeting || !in_meeting {
            self.flush(SYSTEM)?;
        }
        self.gates[SYSTEM].hold_for_speaker = in_meeting;
        self.speakers[SYSTEM] = next;
        if new_meeting {
            self.title = title;
        }
        Ok(())
    }

    fn split(&mut self, s: &Settings) -> Result<()> {
        self.flush_mic(s)?;
        self.release_playback(f64::INFINITY, s)?;
        self.flush(SYSTEM)
    }
    fn finish(mut self, events: &Sender<Event>, s: &Settings) {
        if let Err(e) = self.split(s) {
            let _ = events.send(Event::Warning(self.id, e.to_string()));
        }
        let _ = events.send(Event::Stopped(self.id));
        // Closing metadata goes behind the last audio even when recognition is saturated.
        let end = Work::Finish(self.since.elapsed().as_secs_f64(), self.title, self.skipped);
        if let Err(TrySendError::Full(end)) = self.tx.try_send(end) {
            thread::spawn(move || {
                let _ = self.tx.send(end);
            });
        }
    }
}

// A stalled server must not end the meeting. Bound the memory held by waiting
// clips and keep recording, so later speech is transcribed once it catches up.
fn enqueue(tx: &Sender<Work>, skipped: &mut usize, clip: Clip) -> Result<()> {
    match tx.try_send(Work::Audio(clip)) {
        Ok(()) => Ok(()),
        Err(TrySendError::Full(_)) => {
            *skipped += 1;
            Ok(())
        }
        Err(TrySendError::Disconnected(_)) => bail!("Transcription worker stopped."),
    }
}

impl Engine {
    fn begin(&self, id: u64) -> Result<Active> {
        let log = Transcript::create(Path::new(&self.settings.output_dir), Local::now())
            .context("Cannot create the transcript. Check your output folder.")?;
        let path = log.path.clone();
        let (tx, rx) = bounded(32);
        let engine = self.clone();
        let _ = self.events.send(Event::Started(id, path.clone()));
        thread::spawn(move || {
            let result = engine.write(id, log, rx).map(|_| path);
            let _ = engine.events.send(Event::Done(id, result));
        });
        Ok(Active {
            id,
            tx,
            since: Instant::now(),
            gates: Default::default(),
            echo: (self.settings.echo_cancellation
                && self.settings.mic
                && self.settings.system
                && self.speech.is_some())
            .then(Echo::new),
            speakers: [
                self.settings.your_name.clone(),
                self.settings.remote_speaker_name.clone(),
            ],
            title: String::new(),
            skipped: 0,
            reported: 0,
        })
    }

    fn capture(&self, rx: Receiver<Input>, mut active: Active, demo: bool) {
        let s = &self.settings;
        let drafts = s.live_drafts && matches!(self.speech, Some(Speech::Local(..)));
        let mut muted = false;
        let mut routes = [Route::Selected; 2];
        let mut generations = [0; 2];
        let mut tick = Instant::now();
        let mut sample_index = 0;

        let mut run = || -> Result<()> {
            loop {
                // Audio and controls share a FIFO. A reset is an ordered boundary,
                // even if callbacks are running while the button is pressed.
                match rx.recv_timeout(Duration::from_millis(40)) {
                    Ok(Input::Frame(src, generation, rate, data, at))
                        if generations[src] == generation
                            && routes[src] != Route::Reconnecting
                            && (src != MIC || !muted) =>
                    {
                        active.push(src, rate, &data, at, s)?;
                    }
                    Ok(Input::Route(src, generation, route)) => {
                        if routes[src] != Route::Reconnecting {
                            active.change_device(src, s)?;
                        }
                        generations[src] = generation;
                        routes[src] = route;
                        let _ = self.events.send(Event::Routes(active.id, routes));
                    }
                    Ok(Input::Reset(id)) => {
                        let next = match self.begin(id) {
                            Ok(next) => next,
                            Err(e) => {
                                let _ = self.events.send(Event::Done(id, Err(e)));
                                continue;
                            }
                        };
                        let previous = std::mem::replace(&mut active, next);
                        active.speakers[SYSTEM] = previous.speakers[SYSTEM].clone();
                        active.gates[SYSTEM].hold_for_speaker =
                            previous.gates[SYSTEM].hold_for_speaker;
                        active.title = previous.title.clone();
                        let _ = self.events.send(Event::Routes(active.id, routes));
                        previous.finish(&self.events, s);
                        sample_index = 0;
                    }
                    Ok(Input::Split) => active.split(s)?,
                    Ok(Input::Mute(value)) => {
                        if !muted {
                            active.flush_mic(s)?;
                        }
                        active.gates[MIC] = Gate::default();
                        // Clear the delayed raw mic and any stale playback on unmute.
                        if active.echo.is_some() {
                            active.echo = Some(Echo::new());
                        }
                        muted = value;
                    }
                    #[cfg(any(windows, all(test, target_os = "macos")))]
                    Ok(Input::Speaker {
                        name,
                        title,
                        in_meeting,
                        at,
                    }) => {
                        active.meeting_speaker(name, title, in_meeting, at, s)?;
                    }
                    Ok(Input::Rename(old, new)) => {
                        if active.tx.try_send(Work::Rename(old, new)).is_err() {
                            let _ = self.events.send(Event::Warning(
                                active.id,
                                "Busy. Try renaming again.".into(),
                            ));
                        }
                    }
                    Ok(Input::Fault(msg)) => bail!(msg),
                    Ok(Input::Stop) | Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                        break;
                    }
                    _ => {}
                }
                if tick.elapsed() >= Duration::from_millis(80) {
                    tick = Instant::now();
                    if active.skipped > active.reported {
                        active.reported = active.skipped;
                        let _ = self.events.send(Event::Warning(
                            active.id,
                            format!(
                                "Transcription is too slow. Segments skipped so far: {}. Recording continues.",
                                active.skipped
                            ),
                        ));
                    }
                    if active.gates[SYSTEM].hold_for_speaker {
                        // Polls normally release playback. Bound memory and
                        // latency if a UI Automation call stalls.
                        active.release_playback(
                            tick.saturating_duration_since(active.since).as_secs_f64() - 3.,
                            s,
                        )?;
                    }
                    let mut levels = [0.; 2];
                    for (src, level) in levels.iter_mut().enumerate() {
                        if active.gates[src].idle(s) {
                            active.flush(src)?;
                        }
                        if drafts
                            && active.tx.is_empty()
                            && self.events.len() < 4
                            && let Some(audio) = active.gates[src].draft()
                        {
                            let name = active.speakers[src].clone();
                            let _ = active.tx.try_send(Work::Draft(src, name, audio));
                        }
                        *level = std::mem::take(&mut active.gates[src].peak);
                    }
                    if demo && active.since.elapsed().as_secs_f64() >= sample_index as f64 * 2.5 {
                        let (name, text) = DEMO[sample_index % DEMO.len()];
                        sample_index += 1;
                        let me = name == "Me";
                        if !muted || !me {
                            levels[usize::from(!me)] = 0.1;
                            let _ = active.tx.try_send(Work::Text(Line {
                                name: name.into(),
                                text: text.into(),
                                at: active.since.elapsed().as_secs_f64(),
                                me,
                                duration: text.split_whitespace().count() as f64 / 2.8,
                                ..Line::default()
                            }));
                        }
                    }
                    // A minimized window may stop painting. Drop redundant
                    // meters, never transcript lines or control events.
                    if self.events.len() < 4
                        && self
                            .events
                            .send(Event::Levels(active.id, levels, active.title.clone()))
                            .is_err()
                    {
                        break;
                    }
                }
            }
            Ok(())
        };
        if let Err(e) = run() {
            let _ = self
                .events
                .send(Event::Warning(active.id, format!("{e:#}")));
        }
        active.finish(&self.events, s);
    }

    fn write(&self, id: u64, log: Transcript, rx: Receiver<Work>) -> Result<()> {
        let s = &self.settings;
        let filter = Filter::new(s)?;
        let mut aliases = HashMap::<String, String>::new();
        let mut lines = Vec::<Line>::new();
        let mut partial = false;
        let mut next = 0;
        let (advisor, notes) = self.advisor(id);
        let answers = self.answers(id);
        loop {
            let work = select! {
                recv(notes)->res=>{
                    if let Ok(note)=res && let Some(l)=lines.iter_mut().find(|l|l.id==note.id) {
                        *l=Line{name:l.name.clone(),..note};
                        let _=self.events.send(Event::Line(id,l.clone()));
                    }
                    continue;
                },
                recv(rx)->msg=>msg.context("Missing end of recording")?,
            };
            let mut line = match work {
                Work::Finish(duration, title, skipped) => {
                    log.finish(&lines, duration, &title)?;
                    if partial || skipped > 0 {
                        bail!(
                            "Some speech could not be transcribed. Partial transcript saved to {}",
                            log.path.display()
                        );
                    }
                    return Ok(());
                }
                Work::Rename(old, new) => {
                    for l in &mut lines {
                        if l.name == old {
                            l.name = new.clone();
                        }
                    }
                    for value in aliases.values_mut() {
                        if *value == old {
                            *value = new.clone();
                        }
                    }
                    let _ = self
                        .events
                        .send(Event::Rename(id, old.clone(), new.clone()));
                    aliases.insert(old, new);
                    if let Err(e) = log.save(&lines) {
                        let _ = self
                            .events
                            .send(Event::Warning(id, format!("Cannot save rename: {e}")));
                    }
                    continue;
                }
                Work::Text(line) => line,
                Work::Draft(src, name, samples) => {
                    // Skip stale snapshots when a final clip or control is waiting.
                    // Preview text never enters the log, stats, questions or checks.
                    if s.live_drafts
                        && rx.is_empty()
                        && let Some(text) = self
                            .speech
                            .as_ref()
                            .and_then(|speech| speech.draft(&samples, s))
                        && filter.accepts(s, &text)
                    {
                        let speaker = aliases.get(&name).cloned().unwrap_or(name);
                        let _ = self
                            .events
                            .send(Event::Draft(id, src, Some((speaker, text))));
                    }
                    continue;
                }
                Work::Audio(clip) => {
                    let speech = self.speech.as_ref().context("No speech engine")?;
                    let _ = self.events.send(Event::Transcribing(id, true));
                    let result = speech.recognize(&clip.samples, s);
                    if s.live_drafts && s.local() {
                        let _ = self.events.send(Event::Draft(id, clip.source, None));
                    }
                    let _ = self.events.send(Event::Transcribing(id, false));
                    let text = match result {
                        Err(e) => {
                            partial = true;
                            let _ = self
                                .events
                                .send(Event::Warning(id, format!("Segment failed: {e:#}")));
                            continue;
                        }
                        Ok(t) if filter.accepts(s, &t) => t,
                        Ok(_) => continue,
                    };
                    Line {
                        name: clip.speaker,
                        me: clip.source == MIC,
                        at: clip.at,
                        end: clip.end,
                        duration: clip.duration,
                        text,
                        ..Line::default()
                    }
                }
            };
            if let Some(name) = aliases.get(&line.name) {
                line.name = name.clone();
            }
            line.id = next;
            next += 1;
            let position = lines.partition_point(|l| l.at <= line.at);
            lines.insert(position, line.clone());
            // Keep recognized lines visible even if the output volume disappears.
            let _ = self.events.send(Event::Line(id, line.clone()));
            if let Err(e) = log.save(&lines) {
                let _ = self
                    .events
                    .send(Event::Warning(id, format!("Cannot save transcript: {e}")));
            }
            let reply = answers
                .as_ref()
                .filter(|_| insights::should_answer(s, &line));
            if advisor.is_some() || reply.is_some() {
                let context = lines[position.saturating_sub(s.llm_context_lines)..position]
                    .iter()
                    .map(Line::format)
                    .collect::<Vec<_>>()
                    .join("\n");
                if let Some(tx) = reply {
                    let _ = self.events.send(Event::Answer(id, line.id, None));
                    if tx.send((line.clone(), context.clone())).is_err() {
                        let _ = self.events.send(Event::Answer(
                            id,
                            line.id,
                            Some(Err(anyhow::anyhow!(
                                "Answer workers stopped. Ask again below."
                            ))),
                        ));
                    }
                }
                if let Some(tx) = &advisor {
                    let context = if context.is_empty() {
                        line.format()
                    } else {
                        format!("{context}\n{}", line.format())
                    };
                    let _ = tx.try_send((line, context));
                }
            }
        }
    }

    // Answer workers share a queue and drain it after Stop without holding
    // up transcript saving or the next meeting.
    fn answers(&self, id: u64) -> Option<Sender<(Line, String)>> {
        if self.speech.is_none()
            || !self.settings.answer_enabled
            || self.settings.answer_applies_to == "manual"
        {
            return None;
        }
        let (tx, rx) = unbounded::<(Line, String)>();
        for _ in 0..MAX_CONCURRENT_ANSWERS {
            let rx = rx.clone();
            let s = self.settings.clone();
            let events = self.events.clone();
            thread::spawn(move || {
                for (line, context) in rx {
                    let answer = insights::answer(&s, &line.format(), &context, false);
                    if events
                        .send(Event::Answer(id, line.id, Some(answer)))
                        .is_err()
                    {
                        break;
                    }
                }
            });
        }
        Some(tx)
    }

    fn advisor(&self, id: u64) -> (Option<Sender<(Line, String)>>, Receiver<Line>) {
        if self.speech.is_none() || !self.settings.llm_enabled {
            return (None, crossbeam_channel::never());
        }
        let (tx, rx) = bounded::<(Line, String)>(3);
        let (notes, results) = unbounded();
        let s = self.settings.clone();
        let events = self.events.clone();
        thread::spawn(move || {
            for (mut line, context) in rx {
                if let Err(e) = insights::checks(&s, &mut line, &context) {
                    let _ = events.send(Event::Warning(id, format!("Live checks: {e}")));
                }
                if notes.send(line).is_err() {
                    break;
                }
            }
        });
        (Some(tx), results)
    }
}

const DEMO: [(&str, &str); 6] = [
    ("Me", "Where do we stand on the new reporting view?"),
    (
        "Anna K",
        "The data connection is ready. We can start testing on Thursday.",
    ),
    ("Tom R", "Will the warehouse be available by then?"),
    ("Me", "I’ll confirm with the data team this afternoon."),
    ("Anna K", "I can send you the test accounts before lunch."),
    ("Tom R", "Great. Let’s check in again on Friday."),
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::RATE;
    use std::{
        fs,
        io::{Read, Write},
        net::TcpListener,
    };
    fn read_request(socket: &mut std::net::TcpStream) -> Vec<u8> {
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut buf = vec![];
        loop {
            let mut data = [0; 4096];
            let n = socket.read(&mut data).unwrap();
            assert!(n > 0);
            buf.extend_from_slice(&data[..n]);
            if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buf[..end]).to_lowercase();

                let len = head
                    .lines()
                    .find_map(|s| s.strip_prefix("content-length: "))
                    .unwrap_or("0")
                    .parse::<usize>()
                    .unwrap();
                if buf.len() >= end + 4 + len {
                    return buf;
                }
            }
        }
    }

    #[test]
    fn local_model_lists_and_chat_use_the_selected_protocol() {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", server.local_addr().unwrap());
        let service = thread::spawn(move || {
            for (endpoint, response) in [
                ("GET /api/tags ", r#"{"models":[{"name":"local:3b"}]}"#),
                (
                    "GET /v1/models ",
                    r#"{"data":[{"id":"small"},{"id":"large"},{"id":"small"}]}"#,
                ),
                (
                    "POST /api/chat ",
                    r#"{"message":{"content":"{\"mood\":\"calm\"}"}}"#,
                ),
                (
                    "POST /v1/chat/completions ",
                    r#"{"choices":[{"message":{"content":"Friday"}}]}"#,
                ),
            ] {
                let (mut socket, _) = server.accept().unwrap();
                let request = String::from_utf8(read_request(&mut socket)).unwrap();
                assert!(request.starts_with(endpoint));
                let (head, body) = request.split_once("\r\n\r\n").unwrap();
                // Typed but not saved for the first request, then saved.
                let key = if endpoint.starts_with("GET /api") {
                    "typed-key"
                } else {
                    "saved-key"
                };
                assert!(head.contains(&format!("Bearer {key}")), "{head}");
                if endpoint.starts_with("GET") {
                    assert!(body.is_empty());
                } else {
                    let body: serde_json::Value = serde_json::from_str(body).unwrap();
                    if endpoint == "POST /api/chat " {
                        assert_eq!(body["model"], "local:3b");
                        assert_eq!(body["format"], "json");
                    } else {
                        assert_eq!(body["model"], "large");
                    }
                }
                write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response}",response.len()).unwrap();
            }
        });
        let ollama = insights::models("ollama", &base, "", Some("typed-key ".into())).unwrap();
        crate::keys::save(&base, "saved-key").unwrap();
        let llama = insights::models("llama-server", &format!("{base}/v1/"), "", None).unwrap();
        assert_eq!(ollama, ["local:3b"]);
        assert_eq!(llama, ["large", "small"]);
        let s = Settings {
            llm_enabled: true,
            llm_base_url: base.clone(),
            llm_model: ollama[0].clone(),
            answer_enabled: true,
            answer_api: "llama-server".into(),
            answer_base_url: base,
            answer_model: llama[0].clone(),
            ..Default::default()
        };
        let mut line = Line::default();
        insights::checks(&s, &mut line, "Testing starts on Friday.").unwrap();
        assert_eq!(line.mood, "calm");
        assert_eq!(
            insights::answer(&s, "When?", "Testing starts on Friday.", true).unwrap(),
            "Friday"
        );
        service.join().unwrap();
    }

    #[test]
    fn question_server_handles_typed_and_detected_questions_without_blocking_stop() {
        let dir = tempfile::tempdir().unwrap();
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let s = Settings {
            output_dir: dir.path().to_str().unwrap().into(),
            answer_enabled: true,
            answer_base_url: format!("http://{}", server.local_addr().unwrap()),
            ..Default::default()
        };
        let (ready, waiting) = bounded(1);
        let (release, allow) = bounded(1);
        let service = thread::spawn(move || {
            for manual in [false, true] {
                let (mut socket, _) = server.accept().unwrap();
                let buf = String::from_utf8(read_request(&mut socket)).unwrap();
                assert!(buf.starts_with("POST /api/chat "));
                let body: serde_json::Value =
                    serde_json::from_str(buf.split_once("\r\n\r\n").unwrap().1).unwrap();
                let prompt = body["messages"][0]["content"].as_str().unwrap();
                assert!(prompt.contains("Answer only the question in question_to_answer."));
                assert!(prompt.contains("Never answer or recap earlier questions."));
                let sent: serde_json::Value =
                    serde_json::from_str(body["messages"][1]["content"].as_str().unwrap()).unwrap();
                let transcript = sent["prior_transcript"].as_str().unwrap();
                assert!(
                    transcript.contains("Alex: Testing starts Thursday. What about the budget?")
                );
                assert!(!transcript.contains("Private follow-up"));
                if !manual {
                    assert_eq!(sent["question_to_answer"], "Robin: Is that confirmed?");
                    assert!(!transcript.contains("Is that confirmed?"));
                    ready.send(()).unwrap();
                    allow.recv_timeout(Duration::from_secs(5)).unwrap();
                } else {
                    assert_eq!(sent["question_to_answer"], "Private follow-up");
                }
                let body = r#"{"message":{"content":"Check with Alex."}}"#;
                write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            }
        });
        let (events, rx) = unbounded();
        let engine = Engine {
            events,
            speech: Some(Speech::Server(crate::speech::client(5.).unwrap(), None)),
            settings: Arc::new(s),
        };
        let meeting = engine.begin(1).unwrap();
        let first = Line {
            name: "Alex".into(),
            text: "Testing starts Thursday. What about the budget?".into(),
            me: true,
            ..Default::default()
        };
        meeting.tx.send(Work::Text(first.clone())).unwrap();
        meeting
            .tx
            .send(Work::Text(Line {
                name: "Robin".into(),
                text: "Is that confirmed?".into(),
                ..Default::default()
            }))
            .unwrap();
        waiting.recv_timeout(Duration::from_secs(5)).unwrap();
        meeting.finish(&engine.events, &engine.settings);
        loop {
            let evt = rx.recv_timeout(Duration::from_secs(3)).unwrap();
            if let Event::Done(1, path) = evt {
                let md = fs::read_to_string(path.unwrap()).unwrap();
                assert!(md.contains("Is that confirmed?"));
                assert!(!md.contains("Check with Alex"));
                break;
            }
        }
        release.send(()).unwrap();
        let Event::Answer(1, 1, Some(result)) = rx.recv_timeout(Duration::from_secs(5)).unwrap()
        else {
            panic!("missing late answer")
        };
        assert_eq!(result.unwrap(), "Check with Alex.");
        let lines = [first];
        let q = crate::questions::Question::typed("Private follow-up".into(), &lines, true);
        assert_eq!(
            insights::answer(
                &engine.settings,
                &q.text,
                &q.transcript_context(&lines, 6),
                true
            )
            .unwrap(),
            "Check with Alex."
        );
        service.join().unwrap();
    }

    #[test]
    fn detected_questions_can_finish_out_of_order() {
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let (events, rx) = unbounded();
        let engine = Engine {
            events,
            speech: Some(Speech::Server(crate::speech::client(5.).unwrap(), None)),
            settings: Arc::new(Settings {
                answer_enabled: true,
                answer_base_url: format!("http://{}", server.local_addr().unwrap()),
                ..Settings::default()
            }),
        };
        let requests = engine.answers(7).unwrap();
        let (first_seen, first_ready) = bounded(1);
        let (release, proceed) = bounded(1);
        let service = thread::spawn(move || {
            let reply = |socket: &mut std::net::TcpStream, answer: &str| {
                let body = serde_json::json!({"message": {"content": answer}}).to_string();
                write!(socket, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
            };
            let (mut first, _) = server.accept().unwrap();
            read_request(&mut first);
            first_seen.send(()).unwrap();
            let (mut second, _) = server.accept().unwrap();
            read_request(&mut second);
            reply(&mut second, "Second reply");
            proceed.recv_timeout(Duration::from_secs(5)).unwrap();
            reply(&mut first, "First reply");
        });
        let submit = |id, question: &str| {
            requests
                .send((
                    Line {
                        id,
                        name: "Alex".into(),
                        text: question.into(),
                        ..Line::default()
                    },
                    String::new(),
                ))
                .unwrap();
        };
        submit(1, "When is testing?");
        first_ready.recv_timeout(Duration::from_secs(5)).unwrap();
        submit(2, "What is the budget?");
        let Event::Answer(7, 2, Some(second)) = rx.recv_timeout(Duration::from_secs(5)).unwrap()
        else {
            panic!("the second question should finish while the first is still waiting");
        };
        assert_eq!(second.unwrap(), "Second reply");
        release.send(()).unwrap();
        let Event::Answer(7, 1, Some(first)) = rx.recv_timeout(Duration::from_secs(5)).unwrap()
        else {
            panic!("the first reply should go back to the first question");
        };
        assert_eq!(first.unwrap(), "First reply");
        service.join().unwrap();
    }

    fn teams_call() -> (Active, Receiver<Work>) {
        let (tx, work) = bounded(8);
        let mut active = Active {
            id: 1,
            tx,
            since: Instant::now(),
            gates: Default::default(),
            echo: None,
            speakers: ["Me".into(), "First".into()],
            title: "Teams call".into(),
            skipped: 0,
            reported: 0,
        };
        active.gates[SYSTEM].hold_for_speaker = true;
        (active, work)
    }

    #[test]
    fn playback_change_releases_held_speech_and_preserves_the_mic_and_speaker() {
        let s = Settings::default();
        let (mut active, work) = teams_call();
        active.echo = Some(Echo::new());
        let at = active.since + Duration::from_secs(1);
        // Keep the delayed mic distinct from playback, including the last
        // 60 ms still in the echo filter when the output device changes.
        let voice: Vec<_> = (0..RATE / 2)
            .map(|i| 0.3 * (i as f32 * 0.17).sin())
            .collect();
        active.push(MIC, 16000, &voice, at, &s).unwrap();
        active
            .push(SYSTEM, 48000, &vec![0.2; 24000], at, &s)
            .unwrap();
        active.change_device(SYSTEM, &s).unwrap();
        assert!(active.gates[SYSTEM].hold_for_speaker);
        let Work::Audio(held) = work.try_recv().unwrap() else {
            panic!("Missing playback")
        };
        assert_eq!(held.speaker, "First");
        assert_eq!(held.duration, 0.5);
        assert!(work.is_empty());
        active
            .push(MIC, 16000, &voice, at + Duration::from_millis(500), &s)
            .unwrap();
        active.split(&s).unwrap();
        let Work::Audio(mic) = work.try_recv().unwrap() else {
            panic!("Missing microphone")
        };
        assert_eq!(mic.source, MIC);
        assert_eq!(mic.duration, 1.);
        assert!(work.is_empty());
    }

    #[test]
    fn teams_handoff_counts_from_first_highlight_even_with_slow_confirmation() {
        let s = Settings::default();
        let (mut active, work) = teams_call();
        let mut tracker = crate::speakers::SpeakerTracker::default();
        let first = ["First".to_string()];
        let both = ["First".to_string(), "Second".to_string()];
        let since = active.since;
        for ms in [0, 150, 300] {
            tracker.update(&first, since + Duration::from_millis(ms));
        }
        // Playback starts at 1 s. The second voice starts at 2 s, first
        // lights up at 3 s, and is only confirmed by the poll at 3.8 s.
        let mut previous = 1000;
        for ms in [1800, 2000, 2800, 3000, 3500, 3800, 4000] {
            let at = since + Duration::from_millis(ms);
            let level = if ms <= 2000 { 0.1 } else { 0.2 };
            let samples = vec![level; (ms - previous) as usize * RATE / 1000];
            active.push(SYSTEM, RATE as u32, &samples, at, &s).unwrap();
            let names = if ms < 3000 { &first[..] } else { &both[..] };
            let (name, observed) = tracker.update(names, at);
            active
                .meeting_speaker(name.into(), "Teams call".into(), true, observed, &s)
                .unwrap();
            if ms < 3800 {
                assert!(work.is_empty());
            }
            previous = ms;
        }
        active.split(&s).unwrap();
        for (name, level, seconds) in [("First", 0.1, 1), ("Second", 0.2, 2)] {
            let Work::Audio(clip) = work.try_recv().unwrap() else {
                panic!("expected playback audio")
            };
            assert_eq!(clip.speaker, name);
            assert_eq!(clip.duration, seconds as f64);
            assert_eq!(clip.samples, vec![level; RATE * seconds]);
        }
        assert!(work.is_empty());
    }

    #[test]
    fn teams_cut_follows_a_nearby_pause_in_either_direction() {
        let s = Settings::default();
        // The predicted boundary at 2 s lands inside the first or second word.
        for first_frames in [35, 57] {
            let (mut active, work) = teams_call();
            let samples = [
                vec![0.1; audio::FRAME * first_frames],
                vec![0.; audio::FRAME * 6],
                vec![0.2; audio::FRAME * (94 - first_frames)],
            ]
            .concat();
            let at = active.since + Duration::from_secs(3);
            active.push(SYSTEM, RATE as u32, &samples, at, &s).unwrap();
            for name in ["First", "Second"] {
                active
                    .meeting_speaker(name.into(), "Teams call".into(), true, at, &s)
                    .unwrap();
            }
            active.split(&s).unwrap();
            for (name, level, frames) in [
                ("First", 0.1, first_frames),
                ("Second", 0.2, 94 - first_frames),
            ] {
                let Work::Audio(clip) = work.try_recv().unwrap() else {
                    panic!("missing audio")
                };
                assert_eq!(clip.speaker, name);
                let voice: Vec<_> = clip.samples.into_iter().filter(|x| *x != 0.).collect();
                assert_eq!(voice, vec![level; frames * audio::FRAME]);
            }
            assert!(work.is_empty());
        }
    }

    #[test]
    fn teams_flicker_and_fallback_do_not_steal_the_tail() {
        let s = Settings::default();
        let (mut active, work) = teams_call();
        let mut tracker = crate::speakers::SpeakerTracker::default();
        let since = active.since;
        let first = ["First".to_string()];
        for ms in [0, 150, 300] {
            tracker.update(&first, since + Duration::from_millis(ms));
        }
        active
            .push(
                SYSTEM,
                RATE as u32,
                &vec![0.1; RATE],
                since + Duration::from_secs(1),
                &s,
            )
            .unwrap();
        for (ms, names) in [
            (1000, &["Second".into()][..]),
            (1150, &first[..]),
            (1300, &[][..]),
            (1850, &[]),
            (2350, &[]),
        ] {
            let (name, at) = tracker.update(names, since + Duration::from_millis(ms));
            assert_eq!(name, if ms < 2350 { "First" } else { "" });
            active
                .meeting_speaker(name.into(), "Teams call".into(), true, at, &s)
                .unwrap();
        }
        assert_eq!(active.speakers[SYSTEM], s.remote_speaker_name);
        let Work::Audio(clip) = work.try_recv().unwrap() else {
            panic!("missing audio")
        };
        assert_eq!(clip.speaker, "First");
        assert_eq!(clip.samples, vec![0.1; RATE]);
        assert!(work.is_empty());
    }

    #[test]
    fn a_pause_queues_each_source_without_split_or_stop() {
        let s = Settings::default();
        let (tx, work) = bounded(4);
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
        // Independent 48 kHz devices, each providing 20 ms per callback.
        // 38 quiet frames reach the 750 ms default. The mic also has AEC delay.
        for src in [MIC, SYSTEM] {
            let delay = if src == MIC { TAIL / audio::FRAME } else { 0 };
            for i in 0..(25 + 38 + delay) {
                assert!(work.is_empty());
                let level = if i < 25 { 0.1 } else { 0. };
                active
                    .push(src, 48000, &[level; 960], Instant::now(), &s)
                    .unwrap();
            }
            let Work::Audio(clip) = work.try_recv().unwrap() else {
                panic!("expected speech at the pause")
            };
            assert_eq!(clip.source, src);
            assert_eq!(clip.duration, 0.5);
        }
        active.split(&s).unwrap();
        assert!(work.is_empty());
    }

    #[test]
    fn finishing_flushes_both_sides_before_the_end_marker() {
        let (tx, work) = bounded(8);
        let (events, rx) = unbounded();
        let mut active = Active {
            id: 4,
            tx,
            since: Instant::now(),
            gates: Default::default(),
            echo: None,
            speakers: ["Me".into(), "Kate".into()],
            title: "Weekly".into(),
            skipped: 0,
            reported: 0,
        };
        for gate in &mut active.gates {
            gate.push(
                &vec![0.1; RATE / 2],
                RATE as u32,
                0.5,
                &Settings::default(),
                |_| {},
                |_| panic!("premature split"),
            );
        }
        active.finish(&events, &Settings::default());
        assert!(matches!(rx.try_recv(), Ok(Event::Stopped(4))));
        for name in ["Me", "Kate"] {
            let Work::Audio(clip) = work.try_recv().unwrap() else {
                panic!("missing final speech")
            };
            assert_eq!(clip.speaker, name);
            assert_eq!(clip.duration, 0.5);
        }
        assert!(matches!(work.try_recv(),Ok(Work::Finish(_,title,0)) if title=="Weekly"));
    }

    #[test]
    fn device_changes_submit_old_and_new_audio_in_the_same_meeting_before_stop() {
        let dir = tempfile::tempdir().unwrap();
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let s = Settings {
            output_dir: dir.path().to_str().unwrap().into(),
            transcribe_api: "openai".into(),
            transcribe_base_url: format!("http://{}/v1", server.local_addr().unwrap()),
            transcribe_api_key_env: String::new(),
            ..Default::default()
        };
        let own = crate::speech::server(&s.transcribe_base_url).unwrap();
        crate::keys::save(&own, "audio-key").unwrap();
        let service = thread::spawn(move || {
            for (level, response) in [
                (0.1, "First words."),
                (0.2, "Still here."),
                (0.3, "Temporary mic."),
                (0.4, "Back again."),
            ] {
                let (mut socket, _) = server.accept().unwrap();
                let buf = read_request(&mut socket);
                let start = buf.windows(4).position(|w| w == b"RIFF").unwrap();
                assert!(String::from_utf8_lossy(&buf[..start]).contains("Bearer audio-key"));
                let mut wav = hound::WavReader::new(&buf[start..]).unwrap();
                assert_eq!(wav.spec().sample_rate, RATE as u32);
                let samples: Vec<_> = wav
                    .samples::<i16>()
                    .map(Result::unwrap)
                    .filter(|v| *v != 0)
                    .collect();
                assert_eq!(samples.len(), RATE / 2);
                assert!(
                    samples
                        .iter()
                        .all(|v| (*v - (level * 32767.) as i16).abs() <= 1)
                );
                let body = format!(r#"{{"text":"{response}"}}"#);
                write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            }
        });
        let (events, rx) = unbounded();
        let engine = Engine {
            events,
            speech: Some(Speech::server(&s).unwrap()),
            settings: Arc::new(s),
        };
        let (input, frames) = unbounded();
        let active = engine.begin(1).unwrap();
        let since = active.since;
        let worker = thread::spawn(move || engine.capture(frames, active, false));
        let send = |src, generation, rate: u32, level, end| {
            let mut data = vec![level; rate as usize / 2];
            if rate == 44100 {
                // Leave fractional resampler state above the next device rate.
                data.extend([0.; 2]);
            } else if src == SYSTEM || generation == 2 {
                data.extend(vec![0.; rate as usize]);
            }
            input
                .send(Input::Frame(
                    src,
                    generation,
                    rate,
                    data,
                    since + Duration::from_secs(end),
                ))
                .unwrap();
        };
        send(MIC, 0, 44100, 0.1, 1);
        input
            .send(Input::Route(MIC, 0, Route::Reconnecting))
            .unwrap();
        send(SYSTEM, 0, 48000, 0.2, 3);
        input.send(Input::Route(MIC, 1, Route::Fallback)).unwrap();
        send(MIC, 0, 44100, 0.9, 4); // Late callback from the old device.
        send(MIC, 1, 16000, 0.3, 5);
        input.send(Input::Route(MIC, 2, Route::Selected)).unwrap();
        send(MIC, 2, 48000, 0.4, 7);
        let mut lines = vec![];
        let deadline = Instant::now() + Duration::from_secs(5);
        while lines.len() < 4 {
            match rx.recv_deadline(deadline).unwrap() {
                Event::Line(1, line) => lines.push(line),
                Event::Warning(_, msg) => panic!("{msg}"),
                Event::Stopped(_) | Event::Done(..) => {
                    panic!("Recording ended during a device change")
                }
                _ => {}
            }
        }
        assert_eq!(
            lines.iter().map(|l| l.me).collect::<Vec<_>>(),
            [true, false, true, true]
        );
        assert!(lines.windows(2).all(|pair| pair[0].end < pair[1].at));
        input.send(Input::Stop).unwrap();
        worker.join().unwrap();
        service.join().unwrap();
        while let Ok(event) = rx.recv_timeout(Duration::from_secs(5)) {
            match event {
                Event::Done(1, result) => {
                    let file = fs::read_to_string(result.unwrap()).unwrap();
                    for line in lines {
                        assert_eq!(file.matches(&line.text).count(), 1);
                    }
                    return;
                }
                Event::Warning(_, msg) => panic!("{msg}"),
                Event::Line(..) => panic!("Duplicate recognition"),
                _ => {}
            }
        }
        panic!("Meeting was not saved");
    }

    #[test]
    fn a_stalled_server_skips_clips_but_keeps_recording() {
        let dir = tempfile::tempdir().unwrap();
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let s = Settings {
            output_dir: dir.path().to_str().unwrap().into(),
            transcribe_api: "openai".into(),
            transcribe_base_url: format!("http://{}/v1", server.local_addr().unwrap()),
            transcribe_api_key_env: String::new(),
            ..Default::default()
        };
        let (release, allow) = bounded::<()>(0);
        let service = thread::spawn(move || {
            let mut answered = 0;
            for socket in server.incoming() {
                let mut socket = socket.unwrap();
                if read_request(&mut socket).starts_with(b"GET /done ") {
                    break;
                }
                // Hold the first request until the queue has overflowed.
                let _ = allow.recv();
                answered += 1;
                let body = format!(r#"{{"text":"Words {answered}."}}"#);
                write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            }
            answered
        });
        let url = s.transcribe_base_url.replace("/v1", "/done");
        let (events, rx) = unbounded();
        let engine = Engine {
            events,
            speech: Some(Speech::server(&s).unwrap()),
            settings: Arc::new(s),
        };
        let (input, frames) = unbounded();
        let active = engine.begin(1).unwrap();
        let since = active.since;
        let worker = thread::spawn(move || engine.capture(frames, active, false));
        let speak = |i: u64| {
            let mut data = vec![0.1; RATE / 2];
            data.extend(vec![0.; RATE]);
            let at = since + Duration::from_secs(2 * (i + 1));
            input
                .send(Input::Frame(SYSTEM, 0, RATE as u32, data, at))
                .unwrap();
        };
        // One clip is being recognized and 32 are waiting, so some don't fit.
        (0..40).for_each(speak);
        let next = || rx.recv_timeout(Duration::from_secs(5)).unwrap();
        loop {
            match next() {
                Event::Warning(1, msg) => {
                    assert!(msg.contains("Recording continues"), "{msg}");
                    break;
                }
                Event::Stopped(_) | Event::Done(..) => panic!("Recording ended"),
                _ => {}
            }
        }
        assert!(!worker.is_finished());
        // The server recovers. Speech from here on is recognized again.
        drop(release);
        let mut lines = 0;
        while lines < 32 {
            match next() {
                Event::Line(..) => lines += 1,
                Event::Stopped(_) | Event::Done(..) => panic!("Recording ended"),
                _ => {}
            }
        }
        speak(40);
        input.send(Input::Stop).unwrap();
        worker.join().unwrap();
        let mut last = 0.;
        let error = loop {
            match next() {
                Event::Line(_, line) => last = line.at,
                Event::Done(1, result) => break result.unwrap_err().to_string(),
                _ => {}
            }
        };
        assert!(last > 80., "speech after the stall is missing");
        assert!(error.contains("Partial transcript saved"), "{error}");
        let _ = reqwest::blocking::get(url);
        assert!((33..41).contains(&service.join().unwrap()));
    }

    #[test]
    fn reset_keeps_capture_live_while_old_transcription_is_blocked() {
        let dir = tempfile::tempdir().unwrap();
        let server = TcpListener::bind("127.0.0.1:0").unwrap();
        let s = Settings {
            output_dir: dir.path().to_str().unwrap().into(),
            transcribe_api: "openai".into(),
            transcribe_base_url: format!("http://{}/v1", server.local_addr().unwrap()),
            transcribe_api_key_env: String::new(),
            ..Settings::default()
        };
        let (ready, blocked) = bounded(1);
        let (release, allow) = bounded(1);
        let service = thread::spawn(move || {
            for response in ["before reset", "after reset"] {
                let (mut socket, _) = server.accept().unwrap();
                let buf = read_request(&mut socket);
                assert!(buf.starts_with(b"POST /v1/audio/transcriptions "));
                assert!(buf.windows(4).any(|w| w == b"RIFF"));
                if response == "before reset" {
                    ready.send(()).unwrap();
                    allow.recv_timeout(Duration::from_secs(5)).unwrap();
                }
                let body = format!(r#"{{"text":"{response}"}}"#);
                write!(socket,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
            }
        });
        let (events, rx) = unbounded();
        let engine = Engine {
            events,
            speech: Some(Speech::server(&s).unwrap()),
            settings: Arc::new(s),
        };
        let (input, frames) = unbounded();
        let first = engine.begin(1).unwrap();
        let worker = thread::spawn(move || engine.capture(frames, first, false));
        let audio = |src, generation| {
            Input::Frame(
                src,
                generation,
                RATE as u32,
                vec![0.1; RATE],
                Instant::now(),
            )
        };
        input.send(audio(MIC, 0)).unwrap();
        input.send(Input::Split).unwrap();
        blocked.recv_timeout(Duration::from_secs(5)).unwrap();
        input.send(Input::Mute(true)).unwrap();
        input
            .send(Input::Route(MIC, 0, Route::Reconnecting))
            .unwrap();
        let now = Instant::now();
        input.send(Input::Reset(2)).unwrap();
        loop {
            let evt = rx.recv_timeout(Duration::from_secs(1)).unwrap();
            if matches!(evt, Event::Started(2, _)) {
                break;
            }
            assert!(now.elapsed() < Duration::from_secs(1));
        }
        let latency = now.elapsed();
        assert!(latency < Duration::from_secs(1));
        println!("Reset acknowledged with blocked request in {latency:?}");
        input.send(Input::Route(MIC, 1, Route::Fallback)).unwrap();
        input.send(audio(MIC, 1)).unwrap();
        input.send(audio(SYSTEM, 0)).unwrap();
        input
            .send(Input::Rename("Remote".into(), "Kate".into()))
            .unwrap();
        input.send(Input::Stop).unwrap();
        worker.join().unwrap();
        release.send(()).unwrap();
        let mut files = HashMap::new();
        while files.len() < 2 {
            match rx.recv_timeout(Duration::from_secs(5)).unwrap() {
                Event::Done(id, r) => {
                    files.insert(id, fs::read_to_string(r.unwrap()).unwrap());
                }
                Event::Warning(_, msg) => panic!("{msg}"),
                _ => {}
            }
        }
        service.join().unwrap();
        assert!(files[&1].contains("Me: before reset"));
        assert!(!files[&1].contains("after reset"));
        assert!(files[&2].contains("Kate: after reset"));
        assert!(!files[&2].contains("Me:"));
    }
}

#[cfg(test)]
#[path = "echo_tests.rs"]
mod echo_tests;
