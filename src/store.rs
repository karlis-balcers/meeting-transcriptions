use crate::settings::write_atomic;
use anyhow::{Context, Result};
use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::ErrorKind,
    path::{Path, PathBuf},
};

#[derive(Clone, Default)]
pub struct Line {
    pub id: usize,
    pub name: String,
    pub me: bool,
    pub at: f64,
    // Audio clock at the last voiced frame. Talk time excludes pauses,
    // so at + duration can be much earlier than the actual end.
    pub end: f64,
    pub duration: f64,
    pub text: String,
    pub mood: String,
    pub hits: Vec<String>,
    pub fact: String,
}
impl Line {
    pub fn format(&self) -> String {
        format!("{}: {}", self.name, self.text)
    }
    pub fn same_speaker(&self, next: &Self) -> bool {
        self.name == next.name && self.me == next.me
    }

    pub fn speech_end(&self) -> f64 {
        if self.end > self.at {
            self.end
        } else {
            self.at + self.duration
        }
    }

    pub fn continues_sentence_with(&self, next: &Self) -> bool {
        if !self.same_speaker(next) || self.duration <= 0. || next.at - self.speech_end() > 1.5 {
            return false;
        }
        !ends_sentence(&self.text)
    }
    pub fn questions(&self) -> usize {
        let n = self.text.matches(['?', '？', '؟']).count();
        // Trust the punctuation when there is any. A sentence that ends with a
        // period isn't a question, even if it starts like one.
        if n > 0 || ends_sentence(&self.text) {
            return n;
        }
        usize::from(starts_like_question(&self.text))
    }
}

fn ends_sentence(text: &str) -> bool {
    let text = text
        .trim_end()
        .trim_end_matches(['"', '\'', '”', '’', '»', ')', ']', '}', '」', '』']);
    text.ends_with([
        '.', '!', '?', '…', '。', '！', '？', '؟', '।', '॥', '።', '։',
    ]) && !matches!(
        text.split_whitespace().next_back(),
        Some("Dr." | "Mr." | "Mrs." | "Ms." | "Prof." | "e.g." | "i.e.")
    )
}

fn starts_like_question(text: &str) -> bool {
    const VERBS: &str = "can could would should do does did is are will shall have has";
    const SUBJECTS: &str = "i you we they he she it this that there the anyone someone everyone";
    let mut words = text.split_whitespace().map(|w| {
        w.trim_matches(|c: char| !c.is_alphanumeric())
            .to_lowercase()
    });
    let (Some(first), Some(second), Some(_)) = (words.next(), words.next(), words.next()) else {
        return false;
    };
    let any = |list: &str, word: &str| list.split_whitespace().any(|w| w == word);
    match first.as_str() {
        "what" | "why" | "how" | "when" | "where" | "who" => {
            any(VERBS, &second)
                || any(
                    "was were am about much many long far often time kind",
                    &second,
                )
        }
        "which" => any("one ones of", &second),
        // "Do it tomorrow" and "have the report ready" are requests.
        "do" | "have" => any("i you we they", &second),
        _ => any(VERBS, &first) && any(SUBJECTS, &second),
    }
}

pub fn sentence_text(lines: &[Line]) -> String {
    let mut text = String::new();
    for line in lines {
        let part = line.text.trim();
        if !text.is_empty()
            && !part.starts_with([
                ',', '.', '?', '!', ':', ';', '…', '。', '，', '！', '？', '؟', ')', ']',
            ])
            && !text.ends_with(['(', '[', '“', '«'])
        {
            text.push(' ');
        }
        text.push_str(part);
    }
    text
}

pub fn transcript_text(lines: &[Line], line_break: &str) -> String {
    let mut text = String::new();
    let mut previous: Option<&Line> = None;
    for group in lines.chunk_by(Line::continues_sentence_with) {
        let line = &group[0];
        match previous {
            Some(prev) if prev.same_speaker(line) => text.push_str(line_break),
            prev => {
                if prev.is_some() {
                    text.push_str("\n\n");
                }
                text.push_str(&line.name);
                text.push_str(": ");
            }
        }
        text.push_str(&sentence_text(group));
        previous = Some(line);
    }
    text
}

type Counts = BTreeMap<String, usize>;
#[derive(Default, Serialize, Deserialize, Clone)]
#[serde(default)]
pub struct Speaker {
    pub name: String,
    pub is_me: bool,
    pub words: usize,
    pub questions: usize,
    pub utterances: usize,
    pub talk_seconds: f64,
    pub longest_turn_seconds: f64,
    pub interruptions: usize,
    pub fillers: usize,
    pub talk_share: f64,
    pub wpm: f64,
    pub topics: Counts,
    pub top_topics: Vec<String>,
    pub check_hits: Counts,
    pub fact_checks: Counts,
    pub mood_counts: Counts,
    pub meetings: usize,
    pub talk_share_sum: f64,
    pub first_seen: f64,
    pub last_seen: f64,
    pub history: Vec<Value>,
    #[serde(flatten)]
    extra: BTreeMap<String, Value>,
}
fn bump(counts: &mut Counts, key: &str) {
    if !key.is_empty() {
        *counts.entry(key.into()).or_default() += 1;
    }
}
impl Speaker {
    fn calculate(&mut self, total: f64) {
        self.wpm = self.words as f64 * 60. / self.talk_seconds.max(0.1);
        self.talk_share = if self.meetings == 0 {
            self.talk_seconds / total.max(0.01)
        } else {
            self.talk_share_sum / self.meetings as f64
        };
        let mut topics = self.topics.iter().collect::<Vec<_>>();
        topics.sort_by_key(|(_, n)| std::cmp::Reverse(**n));
        self.top_topics = topics.iter().take(8).map(|(k, _)| (*k).clone()).collect();
    }
    fn merge(&mut self, s: &Self, at: f64, title: &str) {
        self.name = s.name.clone();
        self.is_me |= s.is_me;
        self.meetings += 1;
        self.words += s.words;
        self.questions += s.questions;
        self.utterances += s.utterances;
        self.interruptions += s.interruptions;
        self.fillers += s.fillers;
        self.longest_turn_seconds = self.longest_turn_seconds.max(s.longest_turn_seconds);
        self.talk_seconds += s.talk_seconds;
        self.talk_share_sum += s.talk_share;
        if self.first_seen == 0. || self.first_seen > at {
            self.first_seen = at;
        }
        self.last_seen = self.last_seen.max(at);
        for topic in &s.top_topics {
            bump(&mut self.topics, topic);
        }
        for (old, new) in [
            (&mut self.check_hits, &s.check_hits),
            (&mut self.mood_counts, &s.mood_counts),
            (&mut self.fact_checks, &s.fact_checks),
        ] {
            for (k, v) in new {
                *old.entry(k.clone()).or_default() += v;
            }
        }
        self.history.push(json!({"at":at,"title":title,"talk_seconds":s.talk_seconds,"talk_share":s.talk_share,"wpm":s.wpm}));
        self.history.sort_by(|a, b| {
            a["at"]
                .as_f64()
                .partial_cmp(&b["at"].as_f64())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.history.drain(..self.history.len().saturating_sub(50));
        self.calculate(0.);
    }
}
pub type Speakers = BTreeMap<String, Speaker>;

#[derive(Default, Serialize)]
pub struct Stats {
    pub speakers: Speakers,
    pub transitions: Vec<Value>,
}

pub fn stats(lines: &[Line]) -> Stats {
    let mut speakers = Speakers::new();
    let mut edges = BTreeMap::new();
    let mut total = 0.;
    let mut previous: Option<&Line> = None;
    for l in lines {
        let s = speakers.entry(l.name.clone()).or_default();
        s.name = l.name.clone();
        s.is_me |= l.me;
        s.utterances += 1;
        s.talk_seconds += l.duration;
        s.longest_turn_seconds = s.longest_turn_seconds.max(l.duration);
        s.questions += l.questions();
        total += l.duration;
        for word in l
            .text
            .split(|c: char| !c.is_alphabetic() && c != '\'')
            .filter(|w| !w.is_empty())
        {
            let w = word.to_lowercase();
            s.words += 1;
            if matches!(
                w.as_str(),
                "um" | "uh" | "erm" | "hmm" | "basically" | "actually" | "like"
            ) {
                s.fillers += 1;
            }
            if w.chars().count()>3 && !"that this have they will with would could about from there what your when just like some were their these them then think know because which".split_whitespace().any(|x|x==w) {bump(&mut s.topics,&w);}
        }
        bump(&mut s.mood_counts, &l.mood);
        if !l.fact.is_empty() {
            bump(&mut s.fact_checks, "flagged");
        }
        for hit in &l.hits {
            bump(&mut s.check_hits, hit);
        }
        if let Some(p) = previous
            && p.name != l.name
        {
            *edges.entry((&p.name, &l.name)).or_insert(0) += 1;
            if p.speech_end() > l.at + 0.25 {
                s.interruptions += 1;
            }
        }
        previous = Some(l);
    }
    for s in speakers.values_mut() {
        s.calculate(total);
    }
    Stats {
        speakers,
        transitions: edges
            .into_iter()
            .map(|((a, b), n)| json!({"from":a,"to":b,"count":n}))
            .collect(),
    }
}

const BOOK: &str = "speaker-profiles.json";
pub fn profiles(dir: &Path) -> Result<Speakers> {
    let path = dir.join(BOOK);
    if !path.try_exists()? {
        return Ok(Speakers::new());
    }
    #[derive(Deserialize)]
    struct Book {
        profiles: Speakers,
    }
    let mut book: Book = serde_json::from_slice(&fs::read(path)?)
        .context("Cannot read speaker profiles. Original file preserved.")?;
    for s in book.profiles.values_mut() {
        s.calculate(0.);
    }
    Ok(book.profiles)
}

pub fn update_profiles(dir: &Path, update: impl FnOnce(&mut Speakers)) -> Result<()> {
    // A previous meeting can still be draining when the next one finishes.
    let lock = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(".profiles.lock"))?;
    lock.lock()?;
    let mut book = profiles(dir)?;
    update(&mut book);
    write_atomic(
        &dir.join(BOOK),
        &serde_json::to_vec_pretty(
            &json!({"version":1,"updated_at":Local::now().timestamp(),"profiles":book}),
        )?,
    )
}

pub struct Transcript {
    pub path: PathBuf,
    start: DateTime<Local>,
}

impl Transcript {
    pub fn create(dir: &Path, start: DateTime<Local>) -> Result<Self> {
        fs::create_dir_all(dir)?;
        let stamp = start.format("%Y%m%d_%H%M%S");
        for i in 0.. {
            let suffix = if i == 0 {
                String::new()
            } else {
                format!("-{i}")
            };
            let path = dir.join(format!("transcription-{stamp}{suffix}.md"));
            if stats_path(&path).try_exists()? {
                continue;
            }
            match File::create_new(&path) {
                Ok(file) => {
                    // Windows cannot atomically replace the reservation while its handle is open.
                    drop(file);
                    let log = Self { path, start };
                    log.save(&[])?;
                    return Ok(log);
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e.into()),
            }
        }
        unreachable!()
    }

    pub fn save(&self, lines: &[Line]) -> Result<()> {
        let mut md = format!(
            "# Transcription Log\n\n**Created:** {}\n\n",
            self.start.format("%Y-%m-%d %H:%M:%S")
        );
        if !lines.is_empty() {
            md.push_str(&transcript_text(lines, "  \n"));
            md.push_str("\n\n");
        }
        write_atomic(&self.path, md.as_bytes())
    }

    pub fn finish(&self, lines: &[Line], duration: f64, title: &str) -> Result<()> {
        self.save(lines)?;
        let at = self.start.timestamp_millis() as f64 / 1000.;
        let stats = stats(lines);
        let snapshot = json!({"meeting_title":title,"started_at":at,"duration_seconds":duration,
            "speakers":stats.speakers,"transitions":stats.transitions});
        write_atomic(
            &stats_path(&self.path),
            &serde_json::to_vec_pretty(&snapshot)?,
        )?;
        if !lines.is_empty() {
            update_profiles(self.path.parent().unwrap(), |book| {
                for (name, s) in stats.speakers {
                    book.entry(name).or_default().merge(&s, at, title);
                }
            })?;
        }
        Ok(())
    }
}
fn stats_path(path: &Path) -> PathBuf {
    path.with_file_name(format!(
        "{}-stats.json",
        path.file_stem().unwrap().to_string_lossy()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn questions_need_a_mark_or_a_question_opening_without_punctuation() {
        let count = |text: &str| {
            Line {
                text: text.into(),
                ..Default::default()
            }
            .questions()
        };
        for text in [
            "Can we start Monday?",
            "Vai varam sākt pirmdien?",
            "when can testing start",
            "Is there anything else",
            "do you have the numbers",
            "how about next week",
            "Have we heard from Dr.",
        ] {
            assert_eq!(count(text), 1, "{text}");
        }
        assert_eq!(count("Ready? Can we start?"), 2);
        for text in [
            "Have a nice weekend everyone.",
            "have a nice weekend everyone",
            "Will do that today.",
            "will do that today",
            "Is fine by me",
            "do it tomorrow please",
            "When we finished the tests it was fine",
            "which means we can start",
            "Can we start. Yes, we can.",
        ] {
            assert_eq!(count(text), 0, "{text}");
        }
    }

    #[test]
    fn grouping_uses_speech_end_punctuation_and_both_speaker_fields() {
        let part = |name: &str, at: f64, text: &str| Line {
            name: name.into(),
            at,
            duration: 0.5,
            text: text.into(),
            ..Default::default()
        };
        let lines = [
            Line {
                end: 3.,
                ..part("A", 0., "Can you ask")
            },
            part("A", 3.8, "Dr."),
            part("A", 4.5, "Smith"),
            part("A", 5., ", please?”"),
            part("A", 5.6, "We need"),
            part("B", 6.2, "more time"),
            Line {
                me: true,
                ..part("B", 7., "today")
            },
            Line {
                me: true,
                ..part("B", 10., "Later.")
            },
        ];
        let expected =
            "A: Can you ask Dr. Smith, please?”\nWe need\n\nB: more time\n\nB: today\nLater.";
        assert_eq!(transcript_text(&lines, "\n"), expected);
        let dir = tempfile::tempdir().unwrap();
        let log = Transcript::create(dir.path(), Local::now()).unwrap();
        log.save(&lines).unwrap();
        assert!(fs::read_to_string(log.path).unwrap().ends_with(
            "A: Can you ask Dr. Smith, please?”  \nWe need\n\nB: more time\n\nB: today  \nLater.\n\n"
        ));
    }

    #[test]
    fn fast_restarts_never_truncate_or_lose_profile_updates() {
        let dir = tempfile::tempdir().unwrap();
        let now = Local::now();
        let a = Transcript::create(dir.path(), now).unwrap();
        let b = Transcript::create(dir.path(), now).unwrap();
        assert_ne!(a.path, b.path);
        let line = Line {
            name: "Anna".into(),
            duration: 2.,
            text: "Any questions?".into(),
            ..Line::default()
        };
        std::thread::scope(|scope| {
            for log in [&a, &b] {
                scope.spawn(|| log.finish(std::slice::from_ref(&line), 4., "Test").unwrap());
            }
        });
        let s = &profiles(dir.path()).unwrap()["Anna"];
        assert_eq!((s.words, s.meetings, s.questions), (4, 2, 2));
        assert!(
            fs::read_to_string(&a.path)
                .unwrap()
                .contains("Anna: Any questions?")
        );
        assert!(stats_path(&b.path).exists());
    }
    #[test]
    fn malformed_profiles_are_not_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(BOOK);
        fs::write(&path, "bad").unwrap();
        assert!(update_profiles(dir.path(), |_| {}).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "bad");
    }
}
