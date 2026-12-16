#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod audio;
mod codex;
mod echo;
mod insights;
mod preferences;
mod questions;
mod recording;
mod settings;
mod speech;
mod store;
#[cfg(windows)]
mod teams;
mod ui;

use anyhow::{Context, Result, bail, ensure};
use std::path::PathBuf;

fn main() -> Result<()> {
    whisper_rs::install_logging_hooks();
    let mut args = std::env::args_os().skip(1);
    let Some(cmd) = args.next() else {
        return ui::launch(false, None);
    };
    match cmd.to_str() {
        Some("--demo") => ui::launch(true, args.next().map(PathBuf::from)),
        Some("--prepare-model") => {
            let dir = PathBuf::from(args.next().context("Specify a destination directory")?);
            let path = dir.join(speech::MODEL);
            if !path.is_file() {
                speech::download(&path, |_| {})?;
            }
            speech::Speech::load(&path)?;
            Ok(())
        }
        Some("--smoke-test") => {
            let engine = speech::Speech::load(&speech::model_path())?;
            let s = settings::Settings {
                languages: "en".into(),
                ..Default::default()
            };
            let samples = if let Some(file) = args.next() {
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
            let text = engine.recognize(&samples, &s)?;
            let filter = speech::Filter::new(&s)?;
            if filter.accepts(&s, &text) {
                println!("{text}");
            }
            println!("Local inference OK");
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
