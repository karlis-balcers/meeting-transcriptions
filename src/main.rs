#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod audio;
mod codex;
mod echo;
mod insights;
mod keys;
mod preferences;
mod questions;
mod recording;
mod settings;
#[cfg(any(windows, test))]
mod speakers;
mod speech;
mod store;
#[cfg(windows)]
mod teams;
mod ui;
mod updates;
#[cfg(any(windows, test))]
mod webex;

use anyhow::{Context, Result, bail, ensure};
use std::path::PathBuf;

fn main() -> Result<()> {
    transcribe_cpp::disable_logging();
    let mut args = std::env::args_os().skip(1);
    let Some(cmd) = args.next() else {
        return ui::launch(false, None);
    };
    match cmd.to_str() {
        Some("--demo") => ui::launch(true, args.next().map(PathBuf::from)),
        Some("--prepare-model") => {
            let dir = PathBuf::from(args.next().context("Specify a destination directory")?);
            for model in [speech::PARAKEET, speech::WHISPER] {
                let path = dir.join(model.file);
                if !path.is_file() {
                    model.download(&path, |_| Ok(()))?;
                }
                model.load(&path)?;
            }
            Ok(())
        }
        Some("--smoke-test") => {
            let input = args.next();
            let samples = if let Some(file) = &input {
                let wav = hound::WavReader::open(file)?;
                ensure!(
                    wav.spec().sample_rate == 16000
                        && wav.spec().channels == 1
                        && wav.spec().bits_per_sample == 16,
                    "Use 16 kHz mono PCM16"
                );
                wav.into_samples::<i16>()
                    .map(|v| v.map(|v| v as f32 / 32768.))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                vec![0.; speech::RATE]
            };
            // Exercise the same selection and inference path as a recording.
            // Packaging checks both engines. A supplied WAV tests the default.
            for language in ["auto", "ja"] {
                let s = settings::Settings {
                    languages: language.into(),
                    ..Default::default()
                };
                let model = s.local_model().context("Expected a local speech model")?;
                let path = model
                    .find()
                    .with_context(|| format!("Download {} first", model.name))?;
                let engine = model.load(&path)?;
                let text = engine.recognize(&samples, &s)?;
                if speech::Filter::new(&s)?.accepts(&s, &text) {
                    println!("{text}");
                }
                println!("Local inference OK · {}", model.label(Some(&engine)));
                if input.is_some() {
                    break;
                }
            }
            Ok(())
        }
        Some("--devices") => {
            let devices = audio::devices()?;
            println!(
                "Microphones {}  Playback devices {}",
                devices.mic.len(),
                devices.system.len()
            );
            Ok(())
        }
        _ => bail!("Expected --demo, --prepare-model DIR, --devices or --smoke-test [WAV]"),
    }
}
