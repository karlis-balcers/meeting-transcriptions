use crate::settings::{Settings, home};
use anyhow::{Context, Result, bail, ensure};
use regex::Regex;
use reqwest::blocking::{Client, multipart};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Cursor, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperState};

pub const RATE: usize = 16000;
pub const MODEL: &str = "ggml-base.bin";
const URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.bin";
const SIZE: u64 = 147951465;
const HASH: &str = "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe";

pub fn model_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(bin) = exe.parent()
    {
        let path = if cfg!(target_os = "macos") {
            bin.join("../Resources").join(MODEL)
        } else {
            bin.join(MODEL)
        };
        if path.is_file() {
            return path;
        }
    }
    home().join(MODEL)
}

fn verify(hash: Sha256, bytes: u64) -> Result<()> {
    ensure!(
        bytes == SIZE && format!("{:x}", hash.finalize()) == HASH,
        "Speech model is incomplete or damaged. Reinstall the app or download the model again."
    );
    Ok(())
}

pub fn download(path: &Path, mut progress: impl FnMut(u64)) -> Result<()> {
    let dir = path.parent().context("No model folder")?;
    fs::create_dir_all(dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    let mut response = Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(900))
        .build()?
        .get(URL)
        .send()?
        .error_for_status()?;
    let mut buf = vec![0; 128 * 1024];
    let mut bytes = 0;
    let mut hash = Sha256::new();
    loop {
        let n = response.read(&mut buf)?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        ensure!(bytes <= SIZE, "Unexpected speech model size.");
        hash.update(&buf[..n]);
        tmp.write_all(&buf[..n])?;
        progress(bytes * 100 / SIZE);
    }
    verify(hash, bytes)?;
    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

#[derive(Clone)]
pub enum Speech {
    Local(Arc<Mutex<WhisperState>>),
    Server(Client),
}

impl Speech {
    pub fn load(path: &Path) -> Result<Self> {
        ensure!(
            fs::metadata(path)?.len() == SIZE,
            "Unexpected model size. Reinstall the speech model."
        );
        let bytes = fs::read(path)?;
        verify(Sha256::new().chain_update(&bytes), bytes.len() as u64)?;
        // Loading from memory also works for Windows users with non-ASCII home paths.
        let ctx = WhisperContext::new_from_buffer_with_params(&bytes, Default::default())?;
        Ok(Self::Local(Arc::new(Mutex::new(ctx.create_state()?))))
    }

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
            Self::Local(state) => {
                let mut state = state
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Speech engine failed"))?;
                let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
                params.set_print_progress(false);
                params.set_print_realtime(false);
                params.set_print_special(false);
                params.set_print_timestamps(false);
                params.set_no_context(true);
                params.set_no_timestamps(true);
                params.set_language(s.language());
                params.set_temperature_inc(0.);
                params.set_n_threads(
                    std::thread::available_parallelism().map_or(2, |n| n.get().clamp(1, 6)) as i32,
                );
                if !s.keywords.is_empty() {
                    params.set_initial_prompt(&s.keywords);
                }
                state.full(params, samples)?;
                Ok(state
                    .as_iter()
                    .map(|seg| seg.to_string())
                    .collect::<String>()
                    .trim()
                    .to_owned())
            }
            Self::Server(http) => upload(http, samples, s),
        }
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
    fn key_scope_and_model_integrity() {
        assert!(api_key("https://other.invalid", "OPENAI_API_KEY").is_err());
        assert!(api_key("http://remote.invalid", "").is_err());
        assert!(api_key("http://127.0.0.1:8000/v1", "").unwrap().is_none());
        assert!(verify(Sha256::new(), SIZE).is_err());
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
