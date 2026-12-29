use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub fn home() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join("MeetingTranscriptions")
}

pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().context("Missing parent folder")?;
    fs::create_dir_all(dir)?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    tmp.write_all(bytes)?;
    tmp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

#[derive(Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Check {
    pub name: String,
    pub prompt: String,
    pub applies_to: String,
    pub enabled: bool,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub your_name: String,
    pub remote_speaker_name: String,
    pub languages: String,
    pub keywords: String,
    pub auto_start: bool,
    pub check_for_updates: bool,
    pub minimize_on_record: bool,
    pub teams_window_name: String,
    pub webex_speaker_detection: bool,
    pub output_dir: String,
    pub mic: bool,
    pub system: bool,
    pub echo_cancellation: bool,
    pub input_device_name: String,
    pub output_device_name: String,
    pub record_seconds: u32,
    pub silence_threshold: f32,
    pub silence_duration: f32,
    pub live_drafts: bool,
    pub transcribe_api: String,
    pub transcribe_base_url: String,
    pub transcribe_model: String,
    pub transcribe_api_key_env: String,
    pub transcribe_timeout_seconds: f64,
    pub transcribe_max_retries: u32,
    pub filter_min_chars: usize,
    pub filter_exact: String,
    pub filter_prefixes: String,
    pub filter_contains: String,
    pub filter_regex: String,
    pub llm_enabled: bool,
    pub llm_api: String,
    pub codex_path: String,
    pub llm_base_url: String,
    pub llm_model: String,
    pub llm_reasoning_effort: String,
    pub llm_api_key_env: String,
    pub llm_context: String,
    pub llm_context_lines: usize,
    pub llm_timeout_seconds: f64,
    pub mood_enabled: bool,
    pub fact_check_enabled: bool,
    pub fact_check_applies_to: String,
    pub custom_checks: Vec<Check>,
    pub answer_enabled: bool,
    pub answer_api: String,
    pub answer_base_url: String,
    pub answer_model: String,
    pub answer_reasoning_effort: String,
    pub answer_codex_web_search: bool,
    pub answer_codex_connected_sources: bool,
    pub answer_api_key_env: String,
    pub answer_context: String,
    pub answer_prompt: String,
    pub answer_applies_to: String,
    pub answer_timeout_seconds: f64,
}

impl Default for Settings {
    fn default() -> Self {
        let docs = dirs::document_dir()
            .or_else(dirs::home_dir)
            .unwrap_or_default();
        Self {
            your_name:"Me".into(), remote_speaker_name:"Remote".into(),
            languages:"auto".into(), keywords:String::new(), auto_start:false, minimize_on_record:false,
            check_for_updates:true,
            teams_window_name:"Meeting compact view*".into(), webex_speaker_detection:true,
            output_dir:docs.join("Meeting Transcriptions").to_string_lossy().into(),
            mic:true, system:true, echo_cancellation:true, input_device_name:String::new(), output_device_name:String::new(),
            record_seconds:12, silence_threshold:150., silence_duration:0.75,
            live_drafts:false,
            transcribe_api:"local".into(), transcribe_base_url:String::new(),
            transcribe_model:"gpt-4o-mini-transcribe".into(), transcribe_api_key_env:"OPENAI_API_KEY".into(),
            transcribe_timeout_seconds:30., transcribe_max_retries:1,
            filter_min_chars:2, filter_exact:String::new(), filter_prefixes:String::new(),
            filter_contains:String::new(), filter_regex:String::new(),
            llm_enabled:false, llm_api:"ollama".into(), llm_base_url:"http://127.0.0.1:11434".into(),
            codex_path:String::new(),
            llm_model:"llama3.2:3b".into(), llm_reasoning_effort:String::new(), llm_api_key_env:String::new(), llm_context:String::new(),
            llm_context_lines:6, llm_timeout_seconds:30., mood_enabled:true, fact_check_enabled:true,
            fact_check_applies_to:"everyone".into(),
            custom_checks:vec![Check{name:"Action item".into(), prompt:"Does the latest line assign a task or make a commitment?".into(), applies_to:"everyone".into(),enabled:false}],
            answer_enabled:false, answer_api:"ollama".into(), answer_base_url:"http://127.0.0.1:11434".into(),
            answer_model:"llama3.2:3b".into(), answer_reasoning_effort:String::new(), answer_api_key_env:String::new(),
            answer_codex_web_search:true, answer_codex_connected_sources:true,
            answer_context:String::new(), answer_prompt:"Draft a short answer I can say aloud in the same language. If uncertain, say what to check.".into(),
            answer_applies_to:"others".into(), answer_timeout_seconds:30.,
        }
    }
}

impl Settings {
    pub fn load(dir: &Path) -> Result<Self> {
        let path = dir.join("settings-rust.json");
        let legacy = !path.try_exists()?;
        let path = if legacy {
            dir.join("settings.json")
        } else {
            path
        };
        if !path.try_exists()? {
            return Ok(Self::default());
        }
        let mut s: Self = serde_json::from_slice(&fs::read(&path)?)
            .with_context(|| format!("Cannot read {}", path.display()))?;
        if legacy {
            // Device names are backend-specific. Old output devices on macOS were inputs.
            s.input_device_name.clear();
            s.output_device_name.clear();
            s.auto_start = false;
            if s.transcribe_api != "openai" {
                s.transcribe_api = "local".into();
                s.transcribe_base_url.clear();
                s.transcribe_model = Self::default().transcribe_model;
            }
            if !s.transcribe_base_url.trim().is_empty()
                && !s.transcribe_base_url.starts_with("https://api.openai.com/")
                && s.transcribe_api_key_env == "OPENAI_API_KEY"
            {
                s.transcribe_api_key_env.clear();
            }
            s.record_seconds = s.record_seconds.min(12);
        }
        s.record_seconds = s.record_seconds.clamp(3, 28);
        s.silence_threshold = s.silence_threshold.clamp(1., 32767.);
        s.silence_duration = s.silence_duration.clamp(0.1, 5.);
        s.transcribe_max_retries = s.transcribe_max_retries.min(3);
        s.llm_context_lines = s.llm_context_lines.min(50);
        Ok(s)
    }

    pub fn save(&self) -> Result<()> {
        self.validate()?;
        write_atomic(
            &home().join("settings-rust.json"),
            &serde_json::to_vec_pretty(self)?,
        )
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.mic || self.system,
            "Select a microphone or system audio."
        );
        ensure!(
            !self.your_name.trim().is_empty() && !self.remote_speaker_name.trim().is_empty(),
            "Enter both speaker names."
        );
        ensure!(
            Path::new(&self.output_dir).is_absolute(),
            "Choose an absolute output folder."
        );
        ensure!(
            matches!(self.transcribe_api.as_str(), "local" | "openai"),
            "Choose a transcription engine."
        );
        if let Some(language) = self.language() {
            ensure!(
                crate::speech::known_language(language) || (!self.local() && language == "yue"),
                "Use auto or a language code such as en or lv."
            );
        }
        ensure!(!self.keywords.contains('\0'), "Invalid keywords.");
        Ok(())
    }

    pub fn language(&self) -> Option<&str> {
        self.languages
            .split(',')
            .next()
            .map(str::trim)
            .filter(|s| !s.is_empty() && *s != "auto")
    }
    pub fn local(&self) -> bool {
        self.transcribe_api == "local"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn imports_without_copying_secrets_or_starting_recording() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("settings.json");
        let old = r#"{"your_name":"Kate","openai_api_key":"secret","auto_start":true,"record_seconds":300,"transcribe_api":"parakeet","languages":"lv,en"}"#;
        fs::write(&file, old).unwrap();
        let s = Settings::load(dir.path()).unwrap();
        assert_eq!(s.your_name, "Kate");
        assert_eq!(s.language(), Some("lv"));
        assert!(s.local() && !s.auto_start && s.record_seconds == 12);
        assert!(!serde_json::to_string(&s).unwrap().contains("secret"));
        assert_eq!(fs::read_to_string(file).unwrap(), old);
    }
}
