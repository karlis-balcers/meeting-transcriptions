mod local;
pub use local::{LocalModel, PARAKEET, WHISPER, known_language};

use crate::{keys, settings::Settings};
use anyhow::{Context, Result, ensure};
use regex::Regex;
use reqwest::blocking::{Client, multipart};
use std::{io::Cursor, sync::Arc, time::Duration};

pub const RATE: usize = 16000;

#[derive(Clone)]
pub enum Speech {
    Local(Arc<local::LocalEngine>),
    Server(Client, Option<String>),
}

impl Speech {
    pub fn server(s: &Settings) -> Result<Self> {
        // A new recording asks again if access to the key was denied before.
        keys::retry();
        check_server(s, false)?;
        let key = api_key(base_url(s), &s.transcribe_api_key_env)?;
        Ok(Self::Server(client(s.transcribe_timeout_seconds)?, key))
    }

    pub fn recognize(&self, samples: &[f32], s: &Settings) -> Result<String> {
        match self {
            Self::Local(engine) => engine.run(samples, s, false),
            Self::Server(http, key) => upload(http, key.as_deref(), samples, s),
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

/// Finds missing server settings without contacting the server or reading the
/// saved key. `typed` means the user has entered a key but not saved it yet.
pub fn check_server(s: &Settings, typed: bool) -> Result<()> {
    ensure!(
        !s.transcribe_model.trim().is_empty(),
        "Enter a transcription model."
    );
    let server = server(base_url(s))?;
    let key = typed
        || keys::saved(&server)
        || environment_key(&server, &s.transcribe_api_key_env)?.is_some();
    ensure!(
        key || server != OPENAI,
        "Enter an API key or choose On device."
    );
    Ok(())
}

const OPENAI: &str = "https://api.openai.com";
pub fn base_url(s: &Settings) -> &str {
    let url = s.transcribe_base_url.trim().trim_end_matches('/');
    if url.is_empty() {
        "https://api.openai.com/v1"
    } else {
        url
    }
}

/// The scheme, host and port that a key belongs to.
pub fn server(url: &str) -> Result<String> {
    let parsed = reqwest::Url::parse(url.trim()).context("Check the server URL")?;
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
    Ok(parsed.origin().ascii_serialization())
}

/// The key saved for this server, or the one in the environment variable.
/// Can wait for permission to read the saved key.
pub fn api_key(url: &str, var: &str) -> Result<Option<String>> {
    let server = server(url)?;
    if let Some(key) = keys::read(&server)? {
        return Ok(Some(key));
    }
    environment_key(&server, var)
}

fn environment_key(server: &str, var: &str) -> Result<Option<String>> {
    let var = var.trim();
    // This key belongs to OpenAI. Never send it to another server. Variable
    // names ignore case on Windows.
    if var.is_empty() || (var.eq_ignore_ascii_case("OPENAI_API_KEY") && server != OPENAI) {
        return Ok(None);
    }
    ensure!(
        var.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'),
        "Invalid API key variable name."
    );
    std::env::var(var)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .with_context(|| format!("Enter an API key or set the environment variable {var}."))
        .map(Some)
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

fn upload(http: &Client, key: Option<&str>, samples: &[f32], s: &Settings) -> Result<String> {
    let url = base_url(s);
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
        if let Some(key) = key {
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
        // PATH stands in for a variable that is always set.
        let openai = "https://api.openai.com/v1";
        assert!(api_key(openai, "PATH").unwrap().is_some());
        for var in ["OPENAI_API_KEY", " openai_api_key "] {
            let url = "https://other.invalid";
            assert!(api_key(url, var).unwrap().is_none());
        }
        for lookalike in [
            "https://api.openai.com:8443",
            "https://api.openai.com.invalid",
        ] {
            assert_ne!(server(lookalike).unwrap(), OPENAI);
        }
        assert_eq!(server(openai).unwrap(), OPENAI);
        assert!(api_key("http://remote.invalid", "").is_err());
        assert!(api_key("https://user:key@remote.invalid", "").is_err());
        assert!(api_key("https://remote.invalid", "MISSING_KEY_VARIABLE").is_err());
        assert!(api_key("http://127.0.0.1:8000/v1", "").unwrap().is_none());
    }
    #[test]
    fn saved_keys_go_only_to_their_own_server() {
        let own = "https://scope.invalid:8443/v1";
        keys::save(&server(own).unwrap(), "saved").unwrap();
        assert_eq!(api_key(own, "PATH").unwrap().as_deref(), Some("saved"));
        let same_server = "https://SCOPE.invalid:8443/other/";
        assert_eq!(api_key(same_server, "").unwrap().as_deref(), Some("saved"));
        for other in ["https://scope.invalid/v1", "https://a.scope.invalid:8443"] {
            assert!(api_key(other, "").unwrap().is_none());
        }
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
