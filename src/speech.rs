mod local;
pub use local::{LocalModel, PARAKEET, WHISPER, known_language};

use crate::settings::Settings;
use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use reqwest::blocking::{Client, multipart};
use std::{io::Cursor, sync::Arc, time::Duration};

pub const RATE: usize = 16000;

#[derive(Clone)]
pub enum Speech {
    Local(Arc<local::LocalEngine>),
    Server(Client),
}

impl Speech {
    pub fn server(s: &Settings) -> Result<Self> {
        check_server(s)?;
        Ok(Self::Server(client(s.transcribe_timeout_seconds)?))
    }

    pub fn recognize(&self, samples: &[f32], s: &Settings) -> Result<String> {
        match self {
            Self::Local(engine) => engine.run(samples, s, false),
            Self::Server(http) => upload(http, samples, s),
        }
    }

    // Drafts are optional. Never upload them or wait on another recording.
    pub fn draft(&self, samples: &[f32], s: &Settings) -> Option<String> {
        let Self::Local(engine) = self else {
            return None;
        };
        engine.run(samples, s, true).ok()
    }
}

/// Finds missing server settings without contacting the server.
pub fn check_server(s: &Settings) -> Result<()> {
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
    Ok(())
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

// Text that Whisper-style models tend to invent on silence. A sign-off or link
// has to be the whole clip, because real sentences often start the same way.
const INVENTED: &str = r"(?ix)
    ^(?:you|bye\.|thank\ you\.|paldies!)$
    | ^thank(?:s|\ you)\ for\ watching\b | ^thank\ you\ for\ tuning\ in\b
    | ^(?:thanks\ for\ listening|thank\ you\ (?:for\ joining|very\ much|guys))\W*$
    | \bplease\ subscribe\ to\ my\ channel\b | \blike,?\ (?:share,?\ )?and\ subscribe\b
    | \bi'll\ see\ you\ in\ the\ next\ video\b
    | amara\.org | northstarit\.co\.uk | brandhagen10\.com | abercap\.com
    | ^(?:https?://|www\.)\S+$";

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
            r"^[\W_]+$|^(?:um|\[(?:music|silence|blank_audio)\])$",
        )?];
        // Parakeet stays empty on silence and noise, so keep all it recognizes.
        if s.local_model() != Some(PARAKEET) {
            regex.push(Regex::new(INVENTED)?);
        }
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
        !list(&s.filter_exact).any(|k| t == k)
            && !list(&s.filter_prefixes).any(|k| t.starts_with(&k))
            && !list(&s.filter_contains).any(|k| t.contains(&k))
            && !self.regex.iter().any(|r| r.is_match(&t))
            && !(1..s.filter_min_chars).contains(&t.chars().filter(latin_letter).count())
    }
}

// Count accented letters too, so short words like "jā" or "sí" pass the minimum.
// One character can be a whole word in other scripts, so those have no minimum.
fn latin_letter(c: &char) -> bool {
    c.is_alphabetic() && matches!(*c, '\0'..='\u{24f}' | '\u{1e00}'..='\u{1eff}')
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn filter_keeps_real_sentences_and_short_words() {
        let mut s = Settings::default();
        let speech = [
            "Can you share that in the Teams channel?",
            "Thank you very much. Now let us move to the budget for next year.",
            "Thank you for joining, everyone. Today we pick a vendor.",
            "The plan is at https://example.com and testing starts on Friday.",
            "Jā.",
            "Nē.",
            "Sí.",
            "Да.",
            "네.",
        ];
        let invented = [
            "Thanks for watching!",
            "Thank you for watching, see you next time.",
            "Thank you very much.",
            "Thank you.",
            "Subtitles by the Amara.org community",
            "Don't forget to like, share and subscribe!",
            "www.example.com",
        ];
        // Parakeet, Whisper and a server.
        for (language, api) in [("auto", "local"), ("ja", "local"), ("auto", "openai")] {
            s.languages = language.into();
            s.transcribe_api = api.into();
            let f = Filter::new(&s).unwrap();
            for text in speech {
                assert!(f.accepts(&s, text), "{language} {api} {text}");
            }
            for text in ["", "...", "Um", "[MUSIC]", "a", "ā."] {
                assert!(!f.accepts(&s, text), "{language} {api} {text}");
            }
            let parakeet = s.local_model() == Some(PARAKEET);
            for text in invented {
                assert_eq!(f.accepts(&s, text), parakeet, "{language} {api} {text}");
            }
        }
        s.filter_prefixes = "Thank you for joining".into();
        let f = Filter::new(&s).unwrap();
        assert!(!f.accepts(&s, speech[2]));
    }
    #[test]
    fn filter_preserves_keywords() {
        let mut s = Settings {
            transcribe_api: "openai".into(),
            ..Default::default()
        };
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
