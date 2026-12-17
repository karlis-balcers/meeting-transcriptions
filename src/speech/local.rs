use super::Speech;
use crate::settings::{Settings, home};
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};
use transcribe_cpp::{
    Backend, Model, ModelOptions, RunExtension, RunOptions, SessionOptions, TimestampKind,
    WhisperRunOptions,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalModel {
    pub name: &'static str,
    pub file: &'static str,
    url: &'static str,
    bytes: u64,
    sha256: &'static str,
}

pub const PARAKEET: LocalModel = LocalModel {
    name: "Parakeet Ultra",
    file: "parakeet-ultra-Q8_0.gguf",
    url: "https://huggingface.co/handy-computer/parakeet-ultra-gguf/resolve/a1539be1b849ea7463b88343e5277b373d0c4ea9/parakeet-ultra-Q8_0.gguf",
    bytes: 740_363_168,
    sha256: "007a59761e9258779f189df396b50d12b83bb5b79e66df4b955c230d2f2a0a59",
};

pub const WHISPER: LocalModel = LocalModel {
    name: "Whisper Base",
    file: "ggml-base.bin",
    url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.bin",
    bytes: 147_951_465,
    sha256: "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
};

const PARAKEET_LANGUAGES: &str =
    "bg hr cs da nl en et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk";
// Additional language tokens in the original multilingual Whisper Base vocabulary.
const WHISPER_ONLY: &str = "zh ja ko tr ca ar id hi vi he ms ta no th ur la mi ml cy te fa bn sr az kn mk br eu is hy ne mn bs kk sq sw gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn sa lb my bo tl mg as tt haw ln ha ba jw su";

pub fn known_language(code: &str) -> bool {
    PARAKEET_LANGUAGES
        .split_whitespace()
        .chain(WHISPER_ONLY.split_whitespace())
        .any(|l| l == code)
}

impl Settings {
    pub fn local_model(&self) -> Option<LocalModel> {
        if !self.local() {
            return None;
        }
        // Ultra identifies the spoken language itself. Keep existing non-European
        // language settings usable offline without ever switching to a server.
        if self
            .language()
            .is_some_and(|code| !PARAKEET_LANGUAGES.split_whitespace().any(|l| l == code))
        {
            Some(WHISPER)
        } else {
            Some(PARAKEET)
        }
    }
}

impl LocalModel {
    pub fn download_label(self) -> String {
        format!("Download {} · {} MB", self.name, self.bytes / 1_000_000)
    }

    pub fn cached(self) -> PathBuf {
        home().join(self.file)
    }

    pub fn path(self) -> PathBuf {
        if let Ok(exe) = std::env::current_exe()
            && let Some(bin) = exe.parent()
        {
            let path = if cfg!(target_os = "macos") {
                bin.join("../Resources").join(self.file)
            } else {
                bin.join(self.file)
            };
            if path.is_file() {
                return path;
            }
        }
        self.cached()
    }

    fn verify(self, hash: Sha256, bytes: u64) -> Result<()> {
        ensure!(
            bytes == self.bytes && format!("{:x}", hash.finalize()) == self.sha256,
            "{} is incomplete or damaged. Reinstall the app or download the model again.",
            self.name
        );
        Ok(())
    }

    pub fn download(self, path: &Path, mut progress: impl FnMut(u64)) -> Result<()> {
        let dir = path.parent().context("No model folder")?;
        fs::create_dir_all(dir)?;
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        let mut response = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(900))
            .build()?
            .get(self.url)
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
            ensure!(bytes <= self.bytes, "Unexpected speech model size.");
            hash.update(&buf[..n]);
            tmp.write_all(&buf[..n])?;
            progress(bytes * 100 / self.bytes);
        }
        self.verify(hash, bytes)?;
        tmp.persist(path).map_err(|e| e.error)?;
        Ok(())
    }

    pub fn load(self, path: &Path) -> Result<Speech> {
        let mut file =
            fs::File::open(path).with_context(|| format!("Cannot open {}", self.name))?;
        ensure!(
            file.metadata()?.len() == self.bytes,
            "Unexpected {} size. Reinstall the speech model.",
            self.name
        );
        // Hash in chunks. The native CPU backend then maps the verified file,
        // avoiding an extra model-sized allocation during startup.
        let mut hash = Sha256::new();
        let bytes = std::io::copy(&mut file, &mut hash)?;
        self.verify(hash, bytes)?;
        let model = Model::load_with(
            path,
            &ModelOptions {
                backend: Backend::Cpu,
                ..Default::default()
            },
        )?;
        let session = model.session_with(&SessionOptions {
            n_threads: std::thread::available_parallelism().map_or(2, |n| n.get().clamp(1, 6))
                as i32,
            ..Default::default()
        })?;
        Ok(Speech::Local(self, Arc::new(Mutex::new(session))))
    }

    pub(super) fn options(self, s: &Settings) -> RunOptions {
        let mut options = RunOptions {
            timestamps: TimestampKind::None,
            ..Default::default()
        };
        if self == PARAKEET {
            options.vocabulary = s
                .keywords
                .split([',', ';'])
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
        } else {
            options.language = s.language().map(str::to_owned);
            options.family = Some(RunExtension::Whisper(WhisperRunOptions {
                initial_prompt: (!s.keywords.is_empty()).then(|| s.keywords.clone()),
                condition_on_prev_tokens: Some(false),
                temperature_inc: Some(0.0),
                ..Default::default()
            }));
        }
        options
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_settings_select_ultra_and_preserve_other_languages_and_servers() {
        let mut s = Settings::default();
        assert_eq!(s.local_model(), Some(PARAKEET));
        for code in ["auto", "lv", "en", "lv,en", "de", "uk", "ru", ""] {
            s.languages = code.into();
            s.validate().unwrap();
            assert_eq!(s.local_model(), Some(PARAKEET));
        }
        for code in ["ja", "zh", "ar", "no", "haw", "tr", "ca"] {
            s.languages = code.into();
            s.validate().unwrap();
            assert_eq!(s.local_model(), Some(WHISPER));
        }
        s.languages = "zz".into();
        assert!(s.validate().is_err());
        s.languages = "auto".into();
        s.transcribe_api = "openai".into();
        assert!(s.local_model().is_none());
        s.languages = "yue".into();
        s.validate().unwrap();
    }

    #[test]
    fn local_keywords_are_terms_for_ultra_and_a_prompt_for_whisper() {
        let mut s = Settings {
            languages: "lv".into(),
            keywords: " Rīga, ;Team Alpha; Inese ".into(),
            ..Default::default()
        };
        let opts = PARAKEET.options(&s);
        assert_eq!(opts.vocabulary, ["Rīga", "Team Alpha", "Inese"]);
        assert!(opts.language.is_none() && opts.family.is_none());
        s.languages = "ja".into();
        let opts = WHISPER.options(&s);
        assert_eq!(opts.language.as_deref(), Some("ja"));
        assert!(opts.vocabulary.is_empty());
        let Some(RunExtension::Whisper(w)) = opts.family else {
            panic!("missing Whisper options")
        };
        assert_eq!(w.initial_prompt, Some(s.keywords));
    }

    #[test]
    #[ignore = "requires both packaged models in target/Resources"]
    fn packaged_languages_match_settings() {
        use std::collections::BTreeSet;
        for spec in [PARAKEET, WHISPER] {
            let model = Model::load_with(
                Path::new("target/Resources").join(spec.file),
                &ModelOptions {
                    metadata_only: true,
                    ..Default::default()
                },
            )
            .unwrap();
            let caps = model.capabilities().unwrap();
            println!(
                "{} native streaming: {}",
                spec.name, caps.supports_streaming
            );
            let languages = caps.languages;
            let actual: BTreeSet<_> = languages.iter().map(String::as_str).collect();
            let mut expected: BTreeSet<_> = PARAKEET_LANGUAGES.split_whitespace().collect();
            if spec == WHISPER {
                expected.extend(WHISPER_ONLY.split_whitespace());
            }
            assert_eq!(actual, expected, "{}", spec.name);
        }
    }

    #[test]
    fn rejects_damaged_models_before_native_loading() {
        let dir = tempfile::tempdir().unwrap();
        for model in [PARAKEET, WHISPER] {
            assert!(model.url.ends_with(model.file));
            let path = dir.path().join(model.file);
            fs::write(&path, b"wrong model").unwrap();
            assert!(model.load(&path).is_err());
            // Exercise the checksum check with a small file of the expected length.
            let small = LocalModel { bytes: 11, ..model };
            let Err(error) = small.load(&path) else {
                panic!("corrupt file loaded")
            };
            assert!(error.to_string().contains("damaged"));
        }
    }
}
