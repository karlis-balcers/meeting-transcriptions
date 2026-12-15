# Meeting Transcriptions

A Rust desktop app for live meeting transcripts. Record your microphone, the sound playing through your speakers or headphones, or both. The default engine runs multilingual Whisper Base on your computer.

## Start a meeting

1. Download the matching **3.x** ZIP from [Releases](https://github.com/karlis-balcers/meeting-transcriptions/releases) or use a local build in `dist/`. Older 2.x downloads use the previous engine.
2. On **macOS 14.6+** (Apple Silicon), unzip and drag `MeetingTranscriptions.app` to Applications. On **Windows 10/11 x64**, extract the entire folder and open `MeetingTranscriptions.exe`. Keep `ggml-base.bin` beside the Windows executable.
3. Leave both sources on for a call, or click **Microphone + system audio** to change them. Choose **Start recording** and grant the requested permissions. Pause briefly to see text appear. With both sources on, **Auto echo cancellation** is enabled by default.

The ZIP includes the model. There is no Python, Godot, PyTorch, BlackHole, API key or development tool to install. Builds are unsigned on Windows and ad-hoc signed on macOS, so the OS may ask you to confirm the app. **Try a demo without audio** uses scripted text in a temporary folder and leaves your real profiles alone.

![Compact transcript in demo mode with four turns and two detected questions](docs/screenshot.png)

### During a meeting

The app opens at 460 × 440 and resizes down to 340 × 210. Minimize it normally or enable **Settings → Minimize when recording starts**. Recording and saving continue in the background. Closing the window ends capture and waits for pending transcripts.

| Control | Effect |
| --- | --- |
| **Transcript** | Follows new lines. Scroll up to read earlier speech and scroll back to the bottom to resume following. Use the copy icon for the full speaker-labelled text. |
| **Questions** or **Cmd+K** on Mac, **Ctrl+K** on Windows | Review spoken questions or type your own and press Enter. Click a speaker timestamp to jump to the transcript. Escape returns to the transcript. |
| **Details** | Check audio levels, device names, echo cancellation and live checks. Click a speaker here or in the transcript to rename them. |
| **Microphone icon** | Mutes or unmutes your mic for transcription only. Your conference app is unaffected. |
| **… → Split now** or **S** | Transcribes speech buffered so far without ending the recording. |
| **… → Reset recording** | Saves this meeting and starts a fresh one using the same streams and model. The microphone stays muted if already muted. |
| **Stop** | Ends capture. **Statistics** replaces **Details**. Review talk time, pace and questions. Select a speaker for turns, topics and interruptions. |
| **… → Open folder** | Opens your transcript folder, normally Documents → Meeting Transcriptions. |

The default speech limit is 12 seconds per segment. Silence, Split and a Teams speaker change can end one earlier. On Windows the app looks for the active speaker in Teams compact view. Other calls use **Remote**. Speaker attribution and statistics are estimates.

Each meeting writes a Markdown transcript, a separate `-stats.json` file and updates `speaker-profiles.json`. Meetings started in the same second have distinct filenames. Raw audio stays in memory. Start a **New recording** while an earlier meeting finishes saving if needed.

### Questions and live answers

- **By default**, the app finds spoken questions using punctuation and common English question openings. It shows a nearby reply or an earlier keyword match. Typed questions search the transcript for matching statements. These are quotes that may help answer a question.
- **For generated replies**, enable **Settings → AI answers to questions** before recording. Configure a running Ollama or OpenAI-compatible chat server. Choose **Auto-answer** for others, yourself, everyone or **Typed only**. Automatic drafts appear below the question in the transcript and in **Questions**. Typed questions work during and after a meeting.
- **Privacy** — The answer service receives the question, recent transcript lines, configured context and, for typed questions, a matching earlier excerpt if available. Typed questions and drafts stay out of the saved and copied transcript, statistics and profiles. They clear on reset, a new meeting or exit. The demo uses local matches only. Suggestions can be wrong or unavailable if the server is busy.

### Using speakers without duplicate transcripts

Leave **Microphone**, **System audio** and **Auto echo cancellation** checked in the audio panel. The app uses the captured playback as a reference and filters its delayed echo out of the microphone before speech detection. The system track stays unchanged. This works locally even when transcription uses a server. It adds about 60 ms of microphone buffering.

The filter uses [Sonora’s Rust implementation of WebRTC AEC3](https://docs.rs/sonora-aec3/) to adapt to the sound reaching the mic. You can speak over a video or another participant. Loud, distorted playback and strong room reflections can still cause leakage. If your voice sounds clipped with headphones, switch off **Auto echo cancellation** before recording. With just one source enabled the filter is bypassed.

### Audio troubleshooting

- **macOS** uses a Core Audio tap. In System Settings → Privacy & Security, check Microphone and Screen & System Audio Recording. If the playback device also presents a mic on the same Core Audio device, choose a separate playback endpoint. The app rejects ambiguous devices to avoid recording the mic twice.
- **Windows** uses WASAPI loopback. Enable microphone access for desktop apps and select the playback device your call actually uses.
- If a device disappears, stop, open **… → Audio sources → Refresh** and choose **System default** or another device. For a quick mic test, turn off **System audio**. Watch the meters in **Details**. If the meter moves but speech is missed, lower the threshold under **Settings → Speech detection & filtering**.
- A source build without a bundled model offers **Download speech model**. This retrieves one pinned [multilingual Whisper Base model](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.bin) of about 148 MB. The app verifies SHA-256 before using it. Subsequent launches work offline.

## Settings and migration

The app reads the previous `settings.json` when `settings-rust.json` is absent. It keeps compatible names, language, folder, filters, server and insight settings. The previous file is untouched. Check devices again after upgrading. Automatic recording is off on migration. A comma-separated legacy language list uses the first language. Set `auto` for language detection or a language code such as `lv` or `en` for short lines.

| Platform | Settings folder |
| --- | --- |
| macOS | `~/Library/Application Support/MeetingTranscriptions/` |
| Windows | `%APPDATA%\MeetingTranscriptions\` |

- Local Whisper replaces the managed Parakeet/PyTorch runtime. The app uses [whisper-rs](https://docs.rs/whisper-rs/) with statically linked whisper.cpp on CPU. Existing Parakeet environments, older profile pictures and pasted keys are left in place. Set pictures again under **… → Speaker profiles**. Old Python `.env` files are no longer imported.
- Choose **OpenAI compatible** only if you intend to send audio to the configured endpoint. Enter the base URL including `/v1`, model and the name of a key environment variable. An empty URL selects OpenAI and requires a key. Custom hosts use a dedicated variable, or an empty variable for an unauthenticated local server. The app never copies a pasted API key.
- **Live checks** can use a running Ollama, Laya or OpenAI-compatible server for mood, possible factual issues and custom yes/no questions. **AI answers to questions** uses Ollama or an OpenAI-compatible chat server. Both features send transcript text and context to the selected server. They are off by default on fresh installs. Start optional servers separately. The app no longer manages their installation. Treat model suggestions as unverified.

## Build from source

Packaged users can skip this section. Developers need current stable [Rust](https://rustup.rs/) and CMake. Cargo resolves Rust dependencies from `Cargo.lock`.

- macOS needs Xcode Command Line Tools (including libclang). Install CMake with `brew install cmake`. Run `./run.sh`.
- Windows needs Visual Studio Build Tools with **Desktop development with C++**, the Windows SDK, CMake and LLVM with libclang. Run `run_win.bat`. Set `LIBCLANG_PATH` to the LLVM bin directory if it is outside the standard location.

The launchers prefer a local packaged app when available. Run `cargo run --release --locked` to build directly. For a no-device UI demo use `cargo run --release --locked -- --demo`.

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

Unit tests use synthetic samples, temporary folders and a loopback HTTP server. UI tests cover the minimum window, keyboard input, jumping to a transcript quote and delayed answers. The reset test holds an earlier request open, checks that the new meeting starts and verifies that muted speech and delayed results cannot leak into it.

After building the macOS package, run `cargo test --release --locked speech_overlap -- --ignored --nocapture` to reproduce the speaker-bleed case with two synthesized voices, simulated room reflections and the bundled model. This test uses macOS speech synthesis and reads no microphone input.

### Create an offline package

Run `./packaging/macos.sh` or `.\packaging\windows.ps1` on the target OS. Both build a release, verify the model, exercise local inference and create a ZIP in `dist/`. The optional `install.sh` and `install.ps1` scripts use a local ZIP if present, otherwise the latest checksummed release. They preserve the previous installation and refuse to interrupt a running meeting.

The Tests workflow runs on both OSes. The Release workflow builds both packages. Manual runs produce artifacts. Pushing a version tag publishes the packages and checksums. Before release, test real microphone and playback permissions on each OS, then mute, split, reset during speech, stop, and check both saved transcripts. Verify Teams compact-view naming on Windows.
