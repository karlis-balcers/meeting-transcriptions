mod local;
pub use local::{LocalModel, PARAKEET, WHISPER, known_language};

use crate::settings::Settings;
use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use reqwest::blocking::{Client, multipart};
use std::{
    io::Cursor,
    sync::{Arc, Mutex},
    time::Duration,
};
use transcribe_cpp::Session;

pub const RATE: usize = 16000;

#[derive(Clone)]
pub enum Speech {
    Local(LocalModel, Arc<Mutex<Session>>),
    Server(Client),
}

impl Speech {
    pub fn server(s: &Settings) -> Result<Self> {
        ensure!(
            !s.transcribe_model.trim().is_empty(),
            "Enter a transcription model."
        );
        let url = base_url(s);
        let key = api_key(url, &s.transcribe_api_key_env)?;
        ensure!(
            url != OPENAI || key.is_some(),
            "Set an API key environment variable or choose local transcription."
        );
        Ok(Self::Server(client(s.transcribe_timeout_seconds)?))
    }

    pub fn recognize(&self, samples: &[f32], s: &Settings) -> Result<String> {
        match self {
            Self::Local(model, session) => {
                let mut session = session
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Speech engine failed"))?;
                let result = session.run(samples, &model.options(s))?;
                Ok(result.text.trim().to_owned())
            }
            Self::Server(http) => upload(http, samples, s),
        }
    }

    // Drafts are optional. Never upload them or wait on another recording.
    pub fn draft(&self, samples: &[f32], s: &Settings) -> Option<String> {
        let Self::Local(model, session) = self else {
            return None;
        };
        let result = session
            .try_lock()
            .ok()?
            .run(samples, &model.options(s))
            .ok()?;
        Some(result.text.trim().to_owned())
    }
}

const OPENAI: &str = "https://api.openai.com/v1";
fn base_url(s: &Settings) -> &str {
    let url = s.transcribe_base_url.trim().trim_end_matches('/');
    if url.is_empty() { OPENAI } else { url }
}

pub fn api_key(url: &str, var: &str) -> Result<Option<String>> {
    let parsed = reqwest::Url::parse(url).context("Check the server URL")?;
    ensure!(
        parsed.scheme() == "https"
            || (parsed.scheme() == "http"
                && matches!(parsed.host_str(), Some("localhost" | "127.0.0.1" | "[::1]"))),
        "Use HTTPS for remote servers or HTTP on localhost."
    );
    ensure!(
        parsed.username().is_empty()
            && parsed.password().is_none()
            && parsed.query().is_none()
            && parsed.fragment().is_none(),
        "Use a server base URL without credentials or query parameters."
    );
    let var = var.trim();
    if var.is_empty() {
        return Ok(None);
    }
    ensure!(
        var.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
        "Invalid API key variable name."
    );
    if var == "OPENAI_API_KEY" && parsed.host_str() != Some("api.openai.com") {
        bail!("For a custom server, clear the key variable or use a dedicated variable.");
    }
    Ok(Some(
        std::env::var(var)
            .ok()
            .filter(|s| !s.trim().is_empty())
            .with_context(|| format!("Set {var} or clear the key variable for a local server."))?,
    ))
}

pub fn client(timeout: f64) -> Result<Client> {
    Ok(Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs_f64(timeout.clamp(1., 120.)))
        .build()?)
}

fn wav(samples: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(
        &mut bytes,
        hound::WavSpec {
            channels: 1,
            sample_rate: RATE as u32,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for &v in samples {
        writer.write_sample((v.clamp(-1., 1.) * 32767.) as i16)?;
    }
    writer.finalize()?;
    Ok(bytes.into_inner())
}

fn upload(http: &Client, samples: &[f32], s: &Settings) -> Result<String> {
    let url = base_url(s);
    let key = api_key(url, &s.transcribe_api_key_env)?;
    let wav = wav(samples)?;
    for attempt in 0..=s.transcribe_max_retries {
        let mut form = multipart::Form::new()
            .text("model", s.transcribe_model.clone())
            .part(
                "file",
                multipart::Part::bytes(wav.clone())
                    .file_name("audio.wav")
                    .mime_str("audio/wav")?,
            );
        if let Some(l) = s.language() {
            form = form.text("language", l.to_owned());
        }
        if !s.keywords.is_empty() {
            form = form.text("prompt", s.keywords.clone());
        }
        let mut request = http
            .post(format!("{url}/audio/transcriptions"))
            .multipart(form);
        if let Some(key) = &key {
            request = request.bearer_auth(key);
        }
        match request.send().and_then(|r| r.error_for_status()) {
            Ok(r) => {
                let data: serde_json::Value = r.json()?;
                return Ok(data["text"]
                    .as_str()
                    .context("No text in transcription response")?
                    .trim()
                    .to_owned());
            }
            Err(e)
                if attempt < s.transcribe_max_retries
                    && (e.is_connect()
                        || e.status().is_some_and(|s| s.is_server_error() || s == 429)) =>
            {
                std::thread::sleep(Duration::from_millis(300 << attempt));
            }
            Err(e) => return Err(e.into()),
        }
    }
    unreachable!()
}

pub struct Filter {
    regex: Vec<Regex>,
}
fn list(s: &str) -> impl Iterator<Item = String> + '_ {
    s.split([',', ';'])
        .map(|x| x.trim().to_lowercase())
        .filter(|s| !s.is_empty())
}
impl Filter {
    pub fn new(s: &Settings) -> Result<Self> {
        let mut regex = vec![Regex::new(
            r"(?i)\b(?:https?://|www\.)\S+|\b(?:like|share|subscribe)\b.*\bchannel\b|^[\W_]+$",
        )?];
        for pattern in s
            .filter_regex
            .split([';', ','])
            .map(str::trim)
            .filter(|p| !p.is_empty())
        {
            regex.push(Regex::new(&format!("(?i){pattern}"))?);
        }
        Ok(Self { regex })
    }
    pub fn accepts(&self, s: &Settings, text: &str) -> bool {
        let t = text
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        if t.is_empty() {
            return false;
        }
        if list(&s.keywords).any(|k| t.contains(&k)) {
            return true;
        }
        !matches!(t.as_str(),"bye."|"um"|"you"|"thank you."|"paldies!"|"[music]"|"[silence]"|"[blank_audio]")
            && !list(&s.filter_exact).any(|k|t==k)
            && !list(&s.filter_prefixes).chain(list("thanks for watching,thank you for watching,thanks for listening,thank you for joining,thank you very much,thank you for tuning in,thank you guys.")).any(|k| t.starts_with(&k))
            && !list(&s.filter_contains).chain(list("amara.org,please subscribe to my channel,i'll see you in the next video,www.northstarit.co.uk,brandhagen10.com,www.abercap.com")).any(|k|t.contains(&k))
            && !self.regex.iter().any(|r|r.is_match(&t))
            && !(1..s.filter_min_chars).contains(&t.chars().filter(char::is_ascii_alphabetic).count())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn filter_preserves_keywords() {
        let mut s = Settings::default();
        let f = Filter::new(&s).unwrap();
        assert!(!f.accepts(&s, "Thanks for watching!"));
        s.keywords = "watching".into();
        assert!(f.accepts(&s, "Thanks for watching!"));
        assert!(f.accepts(&s, "Labrīt visiem"));
    }
    #[test]
    fn key_scope() {
        assert!(api_key("https://other.invalid", "OPENAI_API_KEY").is_err());
        assert!(api_key("http://remote.invalid", "").is_err());
        assert!(api_key("http://127.0.0.1:8000/v1", "").unwrap().is_none());
    }
    #[test]
    fn mono_wav_in_memory() {
        let w = hound::WavReader::new(Cursor::new(wav(&[0., 1., -1.]).unwrap())).unwrap();
        assert_eq!(
            (w.spec().sample_rate, w.spec().channels, w.duration()),
            (16000, 1, 3)
        );
    }
}
