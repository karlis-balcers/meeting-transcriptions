use super::Speech;
use crate::settings::{Settings, home};
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use transcribe_cpp::{
    Backend, DeviceType, Error, Model, ModelOptions, RunExtension, RunOptions, Session,
    SessionOptions, TimestampKind, WhisperRunOptions,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalModel {
    pub name: &'static str,
    pub file: &'static str,
    url: &'static str,
    bytes: u64,
    sha256: &'static str,
}

pub struct LocalEngine {
    spec: LocalModel,
    path: PathBuf,
    session: Mutex<Session>,
    // The UI can read the current device without waiting for inference.
    gpu_name: String,
    using_gpu: AtomicBool,
}

#[cfg(windows)]
fn init_windows_backends() -> Result<()> {
    use std::sync::OnceLock;
    use transcribe_cpp::{BackendMask, init_backends_with};
    use windows::{
        Win32::System::LibraryLoader::{
            GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
        },
        core::{s, w},
    };

    // Windows builds delay-load Vulkan. Never enter ggml's Vulkan code without a
    // system loader. Registration is process-global and must precede probing.
    static INIT: OnceLock<transcribe_cpp::Result<()>> = OnceLock::new();
    let result = INIT.get_or_init(|| {
        // SAFETY: use only the system DLL, with terminated constant names.
        // Keep the module loaded for the lifetime of the native registry.
        let vulkan = transcribe_cpp::allowed_backends().contains(BackendMask::VULKAN)
            && unsafe {
                LoadLibraryExW(w!("vulkan-1.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)
                    .is_ok_and(|dll| GetProcAddress(dll, s!("vkGetInstanceProcAddr")).is_some())
            };
        let allowed = if vulkan {
            BackendMask::ALL
        } else {
            BackendMask::CPU
        };
        init_backends_with(None::<&Path>, allowed)
    });
    result.as_ref().map_err(|e| anyhow::anyhow!("{e}")).copied()
}

fn retry_on_cpu<T>(
    result: transcribe_cpp::Result<T>,
    can_fall_back: bool,
    retry: impl FnOnce() -> Result<T>,
) -> Result<T> {
    match result {
        Err(e @ (Error::Backend(_) | Error::OutOfMemory(_))) if can_fall_back => {
            retry().with_context(|| format!("CPU fallback failed after {e}"))
        }
        other => Ok(other?),
    }
}

impl LocalEngine {
    fn open(path: &Path, backend: Backend) -> transcribe_cpp::Result<(Session, String)> {
        let model = Model::load_with(
            path,
            &ModelOptions {
                backend,
                ..Default::default()
            },
        )?;
        let session = model.session_with(&SessionOptions {
            n_threads: std::thread::available_parallelism().map_or(2, |n| n.get().clamp(1, 6))
                as i32,
            ..Default::default()
        })?;
        // Use the device bound to this model, not the list of available devices.
        let device = model.device()?;
        let gpu_name = gpu_label(device.device_type, &device.kind, &device.description);
        Ok((session, gpu_name))
    }

    fn device(&self) -> &str {
        if self.using_gpu.load(Ordering::Relaxed) {
            &self.gpu_name
        } else {
            "CPU"
        }
    }

    pub(super) fn run(&self, samples: &[f32], s: &Settings, draft: bool) -> Result<String> {
        let mut session = if draft {
            self.session.try_lock().ok().context("Speech engine busy")?
        } else {
            self.session
                .lock()
                .map_err(|_| anyhow::anyhow!("Speech engine failed"))?
        };
        let options = self.spec.options(s);
        let result = retry_on_cpu(
            session.run(samples, &options),
            self.using_gpu.load(Ordering::Relaxed),
            || {
                // A larger clip can exhaust GPU memory after a successful load.
                // Recheck the file before reopening and keep the replacement
                // session for subsequent clips, including live drafts.
                self.spec.verify_file(&self.path)?;
                *session = Self::open(&self.path, Backend::Cpu)?.0;
                self.using_gpu.store(false, Ordering::Relaxed);
                Ok(session.run(samples, &options)?)
            },
        )?;
        Ok(result.text.trim().to_owned())
    }
}

fn gpu_label(device: DeviceType, kind: &str, description: &str) -> String {
    if !matches!(device, DeviceType::Gpu | DeviceType::Igpu) {
        return String::new();
    }
    let api = match kind {
        "metal" => "Metal",
        "vulkan" => "Vulkan",
        "cuda" => "CUDA",
        other => other,
    };
    format!("GPU ({api}) · {description}")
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
    pub fn label(self, speech: Option<&Speech>) -> String {
        let device = match speech {
            Some(Speech::Local(engine)) if engine.spec == self => engine.device(),
            _ => "On device",
        };
        format!("{}  ·  {device}", self.name)
    }

    pub fn download_label(self) -> String {
        format!("Download {} · {} MB", self.name, self.bytes / 1_000_000)
    }

    pub fn cached(self) -> PathBuf {
        home().join(self.file)
    }

    // Packages contain a short note under the model's name, so check the size.
    fn is_complete(self, path: &Path) -> bool {
        path.metadata()
            .is_ok_and(|m| m.is_file() && m.len() == self.bytes)
    }

    /// The downloaded model, one placed next to the app, or one left in a
    /// backup by an update from a version that included the models.
    pub fn find(self) -> Option<PathBuf> {
        let exe = std::env::current_exe().unwrap_or_default();
        let bin = exe.parent().unwrap_or(Path::new(""));
        let beside = if cfg!(target_os = "macos") {
            bin.join("../Resources")
        } else {
            bin.to_owned()
        };
        [self.cached(), beside.join(self.file)]
            .into_iter()
            .find(|path| self.is_complete(path))
            .or_else(|| self.find_in(&crate::updates::backups()))
    }

    fn find_in(self, backups: &[PathBuf]) -> Option<PathBuf> {
        const RESOURCES: &str = "Contents/Resources";
        backups
            .iter()
            .flat_map(|dir| {
                [
                    dir.clone(),
                    dir.join(RESOURCES),
                    dir.join("MeetingTranscriptions.app").join(RESOURCES),
                ]
            })
            .map(|dir| dir.join(self.file))
            .find(|path| self.is_complete(path))
    }

    // A later update deletes the backup. Keep its model without a second download,
    // and without using more space when both folders are on the same disk.
    pub fn keep(self, path: PathBuf, cached: &Path) -> PathBuf {
        if !crate::updates::in_backup(&path) {
            return path;
        }
        let copy = || -> Result<()> {
            fs::create_dir_all(cached.parent().context("No model folder")?)?;
            let part = cached.with_extension("part");
            let _ = fs::remove_file(&part);
            if fs::hard_link(&path, &part).is_err() {
                fs::copy(&path, &part)?;
            }
            Ok(fs::rename(part, cached)?)
        };
        match copy() {
            Ok(()) => cached.to_owned(),
            Err(_) => path,
        }
    }

    fn verify(self, hash: Sha256, bytes: u64) -> Result<()> {
        ensure!(
            bytes == self.bytes && format!("{:x}", hash.finalize()) == self.sha256,
            "{} is incomplete or damaged. Download it again.",
            self.name
        );
        Ok(())
    }

    /// An error from `progress` cancels the download.
    pub fn download(self, path: &Path, progress: impl FnMut(u64) -> Result<()>) -> Result<()> {
        // Applies to connecting and to each read, not to the whole download.
        let response = Client::builder()
            .https_only(true)
            .timeout(Duration::from_secs(60))
            .build()?
            .get(self.url)
            .send()
            .context("Could not reach Hugging Face. Check your connection and try again.")?
            .error_for_status()
            .context("Hugging Face could not provide the model. Try again later.")?;
        self.store(response, path, progress)
    }

    fn store(
        self,
        mut source: impl Read,
        path: &Path,
        mut progress: impl FnMut(u64) -> Result<()>,
    ) -> Result<()> {
        let dir = path.parent().context("No model folder")?;
        fs::create_dir_all(dir)?;
        // Quitting midway leaves a large partial file. Remove it on the next try.
        let prefix = format!(".download-{}-", self.file);
        for entry in fs::read_dir(dir)?.flatten() {
            if entry.file_name().to_string_lossy().starts_with(&prefix) {
                let _ = fs::remove_file(entry.path());
            }
        }
        let mut file = tempfile::Builder::new().prefix(&prefix).tempfile_in(dir)?;
        let mut buf = vec![0; 128 * 1024];
        let mut bytes = 0;
        let mut hash = Sha256::new();
        loop {
            let n = source
                .read(&mut buf)
                .context("The download was interrupted. Try again.")?;
            if n == 0 {
                break;
            }
            bytes += n as u64;
            ensure!(bytes <= self.bytes, "Unexpected speech model size.");
            hash.update(&buf[..n]);
            file.write_all(&buf[..n])?;
            progress(bytes * 100 / self.bytes)?;
        }
        self.verify(hash, bytes)?;
        file.persist(path).map_err(|e| e.error)?;
        Ok(())
    }

    fn verify_file(self, path: &Path) -> Result<()> {
        let mut file =
            fs::File::open(path).with_context(|| format!("Cannot open {}", self.name))?;
        ensure!(
            file.metadata()?.len() == self.bytes,
            "Unexpected {} size. Download it again.",
            self.name
        );
        // Hash in chunks to avoid an extra model-sized allocation.
        let mut hash = Sha256::new();
        let bytes = std::io::copy(&mut file, &mut hash)?;
        self.verify(hash, bytes)
    }

    pub fn load(self, path: &Path) -> Result<Speech> {
        self.verify_file(path)?;
        #[cfg(windows)]
        init_windows_backends()?;
        // Auto probes discrete GPUs, then integrated GPUs, then CPU. Weight
        // allocation and session creation can still fail after that probe.
        let (session, gpu_name) =
            retry_on_cpu(LocalEngine::open(path, Backend::Auto), true, || {
                Ok(LocalEngine::open(path, Backend::Cpu)?)
            })?;
        Ok(Speech::Local(Arc::new(LocalEngine {
            spec: self,
            path: path.to_owned(),
            session: Mutex::new(session),
            using_gpu: AtomicBool::new(!gpu_name.is_empty()),
            gpu_name,
        })))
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
    fn reports_discrete_and_integrated_gpus_only_after_selection() {
        assert_eq!(
            gpu_label(DeviceType::Gpu, "vulkan", "Example Graphics"),
            "GPU (Vulkan) · Example Graphics"
        );
        assert_eq!(
            gpu_label(DeviceType::Igpu, "metal", "Example Chip"),
            "GPU (Metal) · Example Chip"
        );
        assert!(gpu_label(DeviceType::Cpu, "cpu", "Example CPU").is_empty());
        assert_eq!(PARAKEET.label(None), "Parakeet Ultra  ·  On device");
    }

    #[test]
    fn retries_compute_failures_once_but_preserves_audio_and_cpu_errors() {
        for error in [
            Error::Backend("device".into()),
            Error::OutOfMemory("weights".into()),
        ] {
            assert_eq!(retry_on_cpu(Err(error), true, || Ok("cpu")).unwrap(), "cpu");
        }
        let no_retry = || -> Result<&str> { panic!("unexpected CPU retry") };
        assert_eq!(retry_on_cpu(Ok("gpu"), true, no_retry).unwrap(), "gpu");
        let input = retry_on_cpu(Err(Error::InputTooLong("clip".into())), true, no_retry);
        assert!(matches!(
            input.unwrap_err().downcast::<Error>(),
            Ok(Error::InputTooLong(_))
        ));
        let cpu = retry_on_cpu(Err(Error::Backend("cpu".into())), false, no_retry);
        assert!(matches!(
            cpu.unwrap_err().downcast::<Error>(),
            Ok(Error::Backend(_))
        ));
        let both = retry_on_cpu::<()>(Err(Error::Backend("gpu".into())), true, || {
            anyhow::bail!("cpu unavailable")
        });
        let message = format!("{:#}", both.unwrap_err());
        assert!(message.contains("gpu") && message.contains("cpu unavailable"));
    }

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
        #[cfg(windows)]
        init_windows_backends().unwrap();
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
    fn downloads_are_verified_cancellable_and_leave_no_partial_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("models").join(PARAKEET.file);
        let model = LocalModel {
            bytes: 5,
            // SHA-256 of "model".
            sha256: "9372c470eeadd5ecd9c3c74c2b3cb633f8e2f2fad799250a0f70d652b6b825e4",
            ..PARAKEET
        };
        for invalid in ["mode", "models", "wrong"] {
            assert!(model.store(invalid.as_bytes(), &path, |_| Ok(())).is_err());
        }
        let cancel = |_| anyhow::bail!("cancelled");
        assert!(model.store("model".as_bytes(), &path, cancel).is_err());
        let files = || fs::read_dir(path.parent().unwrap()).unwrap().count();
        assert_eq!(files(), 0);
        let interrupted = format!(".download-{}-abc", model.file);
        fs::write(path.with_file_name(interrupted), "mod").unwrap();
        assert!(!model.is_complete(&path));
        let mut percent = 0;
        let progress = |p| {
            percent = p;
            Ok(())
        };
        model.store("model".as_bytes(), &path, progress).unwrap();
        assert_eq!((percent, files()), (100, 1));
        assert!(model.is_complete(&path));
    }

    #[test]
    fn reuses_a_model_from_the_backup_of_a_version_that_included_it() {
        let root = tempfile::tempdir().unwrap();
        let model = LocalModel {
            bytes: 5,
            ..PARAKEET
        };
        for resources in [
            "",
            "Contents/Resources",
            "MeetingTranscriptions.app/Contents/Resources",
        ] {
            let work = tempfile::tempdir_in(root.path()).unwrap();
            let [note, backup] = ["previous-1", "previous-2"]
                .map(|name| work.path().join(format!("MeetingTranscriptions-{name}")));
            for (dir, text) in [(&note, "Downloaded separately"), (&backup, "model")] {
                let dir = dir.join(resources);
                fs::create_dir_all(&dir).unwrap();
                fs::write(dir.join(model.file), text).unwrap();
            }
            assert!(model.find_in(std::slice::from_ref(&note)).is_none());
            let found = model.find_in(&[note, backup.clone()]).unwrap();
            let cached = work.path().join("settings").join(model.file);
            assert_eq!(model.keep(found.clone(), &cached), cached);
            assert!(found.is_file(), "the backup stays usable");
            fs::remove_dir_all(backup).unwrap();
            assert_eq!(fs::read(&cached).unwrap(), b"model");
            assert_eq!(model.keep(cached.clone(), &cached), cached);
            assert_eq!(fs::read_dir(cached.parent().unwrap()).unwrap().count(), 1);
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
