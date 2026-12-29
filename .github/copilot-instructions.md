# Meeting Transcriptions

This is a public open-source repository. Follow the [privacy rules](../AGENTS.md) for all contributions. Keep developers' personal details and company affiliations private.

The app is a Rust desktop executable for macOS and Windows. Keep first launch offline in packaged builds. Never install tools, download models or start external services on startup. Packages do not include speech models. Users download one from the setup screen or Settings, or choose a transcription server.

- `src/ui.rs`, `src/ui/` and `src/preferences.rs` use eframe. Keep the 340 × 210 layout usable and show statistics after Stop. Run device enumeration, model loading, downloads and recording off the render thread.
- `src/audio.rs` opens CPAL mic and output streams and produces 16 kHz mono speech clips. Never wait for transcription, disk or network in an audio callback. `src/echo.rs` uses system audio as a reference and filters only the microphone before voice detection. Drain delayed mic samples at meeting boundaries.
- `src/recording.rs` processes ordered capture commands. A full transcription queue skips clips and never ends the recording. Reset keeps streams open, flushes the old session and routes later samples into the new one. Tag every event with its session ID. Old meetings finish in the background and cannot replace current lines or controls.
- `src/speech.rs` and `src/speech/local.rs` use transcribe.cpp for Parakeet Ultra and Whisper Base, or an explicitly configured transcription server. `src/insights.rs` provides optional live checks and answers. `src/questions.rs` provides transcript matches without a server. Keep typed questions and answer suggestions out of the transcript, statistics and profiles. Keep raw audio in memory.
- `packaging/installer.iss` is a per-user Inno Setup installer. It has to work next to in-app updates and `install.ps1`, which use the same folder. `packaging/test-installer.ps1` checks it on the release runner only.
- `src/keys.rs` saves API keys in the macOS Keychain or Windows Credential Manager, one per server. Never write a key to settings, logs or transcripts, and never send it to another server. Read keys off the render thread because macOS can ask for permission. Environment variables stay supported.
- `src/store.rs` owns Markdown, stats and the shared profile book. Keep updates atomic and protect profile read-modify-write with the file lock.
- Teams and Webex speaker detection use Windows UI Automation. Fall back to the configured remote speaker.
- Run `cargo fmt --check`, `cargo clippy --locked --all-targets -- -D warnings` and `cargo test --locked`. Tests use synthetic audio, temporary folders and a loopback mock. See README for packaging and hardware checks.
