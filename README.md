# Meeting Transcriptions

A Rust desktop app for live meeting transcripts. Record your microphone, the sound playing through your speakers or headphones, or both. [Parakeet Ultra](https://huggingface.co/moondream/parakeet-ultra) transcribes offline using a compatible GPU when available and the CPU otherwise. It is a separate, one-time download inside the app, with no Python or API key required. You can also skip it and use the OpenAI API or your own transcription server.

## Install a prebuilt app

Download the file for your computer and [SHA256SUMS](https://github.com/karlis-balcers/meeting-transcriptions/releases/latest/download/SHA256SUMS) from the **same [latest release](https://github.com/karlis-balcers/meeting-transcriptions/releases/latest)**. Choose a release marked **v3.0.0 or later**. The app is a small download without speech models. You choose how to transcribe on the first launch. The **Source code** archives are for developers.

| Platform | Download | After verification |
| --- | --- | --- |
| Windows 10/11 x64 | [Windows installer](https://github.com/karlis-balcers/meeting-transcriptions/releases/latest/download/MeetingTranscriptions-windows-x64-setup.exe) | Open it and follow the steps. It installs for your user account without administrator rights and adds a Start menu shortcut. |
| Windows without installing | [Windows ZIP](https://github.com/karlis-balcers/meeting-transcriptions/releases/latest/download/MeetingTranscriptions-windows-x64.zip) | Right-click the ZIP, choose **Extract All** and pick a folder you will keep, then open `MeetingTranscriptions.exe`. |
| macOS 14.6+ on Apple Silicon | [Mac ZIP](https://github.com/karlis-balcers/meeting-transcriptions/releases/latest/download/MeetingTranscriptions-macos-arm64.zip) | Unzip and drag `MeetingTranscriptions.app` to **Applications**, then open it. |

### Verify the download

Save both files in the same folder and keep their original names. Open PowerShell or Terminal in that folder. If verification fails or the checksum is missing, stop and download both files again from the same release.

**Windows PowerShell** prints `Checksum OK` when the installer matches. For the ZIP, change the name in the first line.

```powershell
$file = 'MeetingTranscriptions-windows-x64-setup.exe'
$entry = @(Get-Content .\SHA256SUMS | Where-Object { $_.EndsWith("  $file") })
if ($entry.Count -eq 1 -and $entry[0] -eq "$((Get-FileHash $file -Algorithm SHA256 -ErrorAction Stop).Hash)  $file") {
    'Checksum OK'
} else {
    throw 'Missing or incorrect SHA-256 checksum'
}
```

**macOS Terminal** prints the filename followed by `OK` when the ZIP matches.

```sh
awk '$2 == "MeetingTranscriptions-macos-arm64.zip"' SHA256SUMS | shasum -a 256 -c -
```

### Set up transcription

The first screen offers two ways to transcribe. You can change this later under **Settings → Transcription**.

- **On your computer** - click **Download Parakeet Ultra · 740 MB**. The model comes from Hugging Face, and the app checks its SHA-256 before using it. You need the internet only for this download. It is kept in your settings folder, so app updates don't download it again.
- **With an API key or your own server** - click **Use an API key or your own server**, paste your key and save. For a server other than OpenAI, enter its URL too. Nothing is downloaded, and your audio goes to the server you choose. See [API keys](#api-keys) for where the key is kept.

### First launch and updates

The checksum detects damaged or mismatched downloads. It cannot verify the publisher's identity. Windows builds are unsigned, so Microsoft Defender SmartScreen can warn you about an unknown publisher. The Mac app has an ad hoc signature and hasn't been notarized. If macOS can't verify the developer, [Apple's first-launch guide](https://support.apple.com/en-us/102445) explains the **Open Anyway** option in **System Settings → Privacy & Security**. Use it only if you trust the release and the checksum matches. Stop if your system reports damage or malware.

Packaged apps keep the first launch offline until you choose to download a model or use a server. On later launches they check GitHub for a newer stable release in the background. The check sends no audio, transcript or settings. To turn it off, clear **Settings → Updates → Check for updates on startup** and click **Save**. You can still check manually from **… → Updates**.

When an update is available, click the notice to see the version and download size. Choose **Download update** to fetch the ZIP. It does not include speech models, so the app keeps using the one you have. The app verifies the size and SHA-256 against the GitHub release before unpacking it. On Mac it also checks the app signature. Finish your recording and wait for saves to complete, then choose **Restart and install**. Each install keeps the version you had in a `MeetingTranscriptions-previous-…` folder next to the app and removes older backups. Backup folders with files the app does not recognize stay in place. You can remove the backup once the new version works.

Versions up to 3.0.8 included the speech models. The first launch after updating from one of them reuses the model from the backup, so open the new version once before removing it.

If you don't see **Updates** or the app folder isn't writable, quit the app and replace the extracted folder or app bundle manually using the verified ZIP. Settings and saved meetings are stored separately.

To remove an installed Windows app, open **Settings → Apps → Installed apps** in Windows. The uninstaller asks whether to delete the downloaded speech models too. Settings, speaker profiles, transcripts and saved [API keys](#api-keys) stay.

## Start a meeting

Leave both sources on for a call, or click **Microphone + system audio** to change them. Choose **Start recording** and grant the requested permissions. Pause briefly to see text appear. With both sources on, **Auto echo cancellation** is enabled by default.

**Try a demo without audio** uses scripted text in a temporary folder and leaves your real profiles alone.

![Compact transcript in demo mode with four turns and two detected questions](docs/screenshot.png)

### Check GPU acceleration

Open **Settings → Transcription → On device** after the model loads, or **Details** while recording. The app shows the model and the device it actually uses. Both local models try discrete GPUs first, then integrated GPUs.

- **GPU (Metal)** uses the Apple silicon GPU.
- **GPU (Vulkan)** uses a compatible Windows graphics driver, including on NVIDIA RTX cards. The packaged app needs no CUDA Toolkit or Vulkan SDK.
- **CPU** means the model is running on the processor. If the GPU runs out of memory or reports a backend error during transcription, the app retries that clip on the CPU and keeps using it until the model reloads.

Some CPU activity is normal even with GPU acceleration. Audio capture, filtering and parts of transcription still run on the CPU.

### Choose a transcription language

Under **Settings → Transcription → On device**, the app uses one of two models. Each is downloaded once, when you click its download button. The audio panel shows which model is active. Only that model loads into memory.

- **Parakeet Ultra** detects the spoken language automatically. Use `auto` for English, Latvian and the other [supported European languages](https://huggingface.co/handy-computer/parakeet-ultra-gguf). Entering a supported code like `lv` also selects Ultra and still allows language detection.
- **Whisper Base** (148 MB) handles other supported languages offline. Enter the language code in **Language**, for example `ja` for Japanese. Switch back to `auto` for Ultra.
- Under **Names & keywords**, separate names or phrases with commas or semicolons to help Ultra recognize them.

### During a meeting

The app opens at 460 × 440 and resizes down to 340 × 210. Minimize it normally or enable **Settings → Minimize when recording starts**. Recording and saving continue in the background. If you close the window during a recording or while a transcript is saving, choose **Finish and quit** to stop recording and save the remaining transcription, **Quit now** to discard unfinished transcription and keep saved text, or **Keep open** to continue.

On Windows, the display holds still while you move or resize the window. Recording, transcription and saving continue. When you release the window, the transcript catches up or keeps your place if you scrolled back.

| Control | Effect |
| --- | --- |
| **Transcript** | Joins unfinished phrases from the same speaker and audio source across gaps of up to 1.5 seconds. Punctuation and longer pauses start a new line. The copy icon and saved transcript use the same grouping. Scroll up to read earlier speech and return to the bottom to follow along. |
| **Questions** or **Cmd+K** on Mac, **Ctrl+K** on Windows | Review spoken questions or type your own and press Enter. Click a speaker timestamp to jump to the transcript. Escape returns to the transcript. |
| **Details** | Check audio levels, device names, echo cancellation and live checks. Click a speaker here or in the transcript to rename them. |
| **Microphone icon** | Mutes or unmutes your mic for transcription only. Your conference app is unaffected. |
| **… → Split now** or **S** | Transcribes speech buffered so far without ending the recording. |
| **… → Reset recording** | Saves this meeting and starts a fresh one using the same streams and model. The microphone stays muted if already muted. |
| **Stop** | Ends capture. **Statistics** replaces **Details**. Review talk time, pace and questions. Select a speaker for turns, topics and interruptions. |
| **… → Open folder** | Opens your transcript folder, normally Documents → Meeting Transcriptions. |

The app checks each source every 20 ms. By default, a **0.75-second pause** sends the speech so far for transcription. A brief click during a pause is ignored. If Windows stops delivering playback audio, the app counts any quiet audio already received toward the pause. **Transcribing…** appears while the speech engine works. Continuous speech is split at 12 seconds by default. In the last second before that limit, a brief pause can end the clip to avoid cutting a word. **Split now** and a Teams or Webex speaker change can also end a segment early.

For an earlier preview, enable **Settings → Transcription → On device → Show live drafts while speaking**. The app transcribes the growing clip locally about once a second when the model is free. The italic draft can change as more speech arrives. Only final text is saved, copied, counted or used for questions and live checks. Drafts use extra processing power and are off by default. Server transcription continues to send complete clips only.

On Windows the app watches Teams compact view and the speaker highlights on visible tiles in the full meeting window. For the Webex desktop app, it reads the English **Speaking** status on visible participant tiles in the main meeting window. Keep Webex unminimized and enable system audio capture. The **Detect Webex speakers** checkbox in preferences is on by default.

The app buffers roughly 1.5 seconds of playback. Once a new name is confirmed, it counts back one second from the first speaker indication and looks for a pause within 320 ms of that point. With no nearby pause, it uses the one-second estimate. Losing the speaker indication keeps earlier speech with the last known speaker and falls back to **Remote speaker**. Overlapping voices, missing indications and unusual delays can still cause mistakes.

Each meeting writes a Markdown transcript, a separate `-stats.json` file and updates `speaker-profiles.json`. Meetings started in the same second have distinct filenames. Raw audio stays in memory. Start a **New recording** while an earlier meeting finishes saving if needed.

### Questions and live answers

- **By default**, the app finds spoken questions using punctuation. If the text has no punctuation, it looks for common English question openings. It shows a nearby reply or an earlier keyword match. Typed questions search the transcript for matching statements. These are quotes that may help answer a question.
- **For generated replies**, enable **Settings → AI answers to questions** before recording. Choose an AI provider and set **Auto-answer** for others, yourself, everyone or **Typed only**. Up to four automatic drafts can run at once. Additional questions wait for an available worker. Drafts appear below their question in the transcript and in **Questions**. Typed questions work during and after a meeting.
- **Privacy** — The answer service receives the question, recent transcript lines, configured context and, for typed questions, a matching earlier excerpt if available. Typed questions and drafts stay out of the saved and copied transcript, statistics and profiles. They clear on reset, a new meeting or exit. The demo uses local matches only. Suggestions can be wrong or unavailable if the server is busy.

### Using Codex CLI

1. If needed, [install Codex CLI](https://developers.openai.com/codex/cli/) and run `codex login` in a terminal.
2. Under **Settings → Optional insights**, enable **AI answers to questions** or **Live checks**. Choose **Codex CLI**. The app detects the executable on your PATH and in common desktop install locations and checks its version and sign-in. Use **Check Codex CLI** to recheck. Leave **Codex executable** blank for automatic detection, or enter the full path to the executable if you need to use a specific installation.
3. Pick **Model**, choose a **Reasoning** level offered by that model and save. You can also leave both at their defaults. Each feature remembers its own choices. Try **low** for faster replies when available.
4. Codex answers use live web search and the apps, plugins and MCP servers enabled in your Codex CLI setup by default. Under **AI answers to questions**, use **Allow web search** or **Use connected Codex apps and plugins** to turn either source off. Lookups may send parts of the question or transcript to search or connected services. The app applies read-only approval policies in the respective configuration scopes for user and plugin MCP servers. Codex needs a working connection and permission to read each source.

The app runs [Codex in headless mode](https://developers.openai.com/codex/noninteractive/) with your existing sign-in. You don't need a server URL or a key in the app. Each request runs in a temporary directory with a read-only sandbox and ephemeral session. The app sends meeting text through standard input and uses the final reply.

**Privacy and usage** — The CLI runs on this computer and sends the selected text and context to OpenAI. Audio stays with your selected transcription engine. Live checks can make a request for every transcript segment. To send text only when you ask, leave **Live checks** off and choose **Typed only** for answers.

### Using a local chat server

Start the server separately. In **Settings → Optional insights**, enable **Live checks** or **AI answers to questions**. Each has its own server and model. Audio transcription still uses the engine chosen under **Transcription**.

| Server | Default URL | Model |
| --- | --- | --- |
| Ollama | `http://127.0.0.1:11434` | Click **List models** and choose an installed chat model, or type its name. |
| llama-server (llama.cpp) | `http://127.0.0.1:8080` | Leave **Model** blank for a single loaded model. In router mode, choose a model or type its ID. URLs ending in `/v1` also work. |
| OpenAI compatible | Enter the API base URL including `/v1` | Choose a listed model or type its ID. |

Leave **API key** blank for a local server without authentication. **List models** contacts only the selected server and sends no meeting text. You can enter a model manually if the server doesn't provide a list. **Live checks** also supports Laya.

### Using speakers without duplicate transcripts

Leave **Microphone**, **System audio** and **Auto echo cancellation** checked in the audio panel. The app uses the captured playback as a reference and filters its delayed echo out of the microphone before speech detection. The system track stays unchanged. This works locally even when transcription uses a server. It adds about 60 ms of microphone buffering.

The filter uses [Sonora’s Rust implementation of WebRTC AEC3](https://docs.rs/sonora-aec3/) to adapt to the sound reaching the mic. You can speak over a video or another participant. Loud, distorted playback and strong room reflections can still cause leakage. If your voice sounds clipped with headphones, switch off **Auto echo cancellation** before recording. With just one source enabled the filter is bypassed.

### Audio troubleshooting

- **macOS** uses a Core Audio tap. In System Settings → Privacy & Security, check Microphone and Screen & System Audio Recording. If the playback device also presents a mic on the same Core Audio device, choose a separate playback endpoint. The app rejects ambiguous devices to avoid recording the mic twice.
- **Windows** uses WASAPI loopback. Enable microphone access for desktop apps and select the playback device your call actually uses.
- **System default** follows changes to your microphone or playback device during recording. If a device you chose by name disconnects, the app temporarily uses the system default and switches back when the selected device is ready. This does not change your saved settings.
- If no device is available, the app keeps retrying. Check **Details** to see which source is reconnecting or using a temporary device. The other source keeps recording, mute stays on if set, and the same transcript continues. Speech on a disconnected source can be missed during the switch.
- If text appears only after long stretches of speech, watch the meters in **Details**. If room noise keeps the meter above the white marker during pauses, raise **Noise threshold** under **Settings → Speech detection & filtering**. Lower it if quiet speech is missed. Set **Pause** to 1 or 2 seconds if you prefer longer pauses between turns.
- If a transcription server is too slow or stops responding, the app skips new speech segments once its queue is full. It shows how many were skipped and keeps recording.
- If a model download fails, click the button again. Quitting or **Cancel download** discards the partial file. The app verifies the pinned SHA-256 before loading [Parakeet Ultra Q8](https://huggingface.co/handy-computer/parakeet-ultra-gguf/tree/a1539be1b849ea7463b88343e5277b373d0c4ea9) (740 MB) or [Whisper Base](https://huggingface.co/ggerganov/whisper.cpp/blob/5359861c739e955e79d9a303bcbc70fb988958b1/ggml-base.bin) (148 MB). Subsequent launches work offline.

## Settings and migration

The app reads the previous `settings.json` when `settings-rust.json` is absent. It keeps compatible names, language, folder, filters, server and insight settings. The previous file is untouched. Check devices again after upgrading. Automatic recording is off on migration. A comma-separated legacy language list uses the first language. Existing local configurations using `auto`, `en` or `lv` now use Parakeet Ultra. Existing OpenAI-compatible transcription settings stay on the selected server.

| Platform | Settings folder |
| --- | --- |
| macOS | `~/Library/Application Support/MeetingTranscriptions/` |
| Windows | `%APPDATA%\MeetingTranscriptions\` |

- The app uses [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) through its Rust bindings for both local models. Existing Parakeet environments, older profile pictures and pasted keys are left in place. Set pictures again under **… → Speaker profiles**. Old Python `.env` files are no longer imported.
- Choose **OpenAI compatible** only if you intend to send audio to the configured endpoint. Enter the base URL including `/v1`, model and [API key](#api-keys). An empty URL selects OpenAI and requires a key. Leave the key blank for an unauthenticated local server.
- **Live checks** can estimate mood, flag possible factual issues and answer custom yes/no questions. Both live checks and AI answers send transcript text and context to the selected provider. They are off by default on fresh installs. Treat model suggestions as unverified.

### API keys

Paste a key under **API key** in Settings and click **Save**. The app keeps it in the macOS Keychain or Windows Credential Manager, never in its settings files. Both belong to your user account, so this works from any folder without installing the app.

- Each key belongs to one server address and is sent only there. Transcription and AI answers on the same server share a key.
- After an app update, macOS asks once for permission to use the key, because the app has no Apple developer signature. Choose **Always Allow**.
- To remove a key, click **Remove key** and save. You can also delete the `MeetingTranscriptions` entry in Keychain Access or Credential Manager.
- Environment variables still work. Open **Use an environment variable** and enter its name. A saved key is used first. `OPENAI_API_KEY` is sent only to OpenAI.

## Privacy

The app has no telemetry. It connects to other computers only for these features:

- **Updates** - checks GitHub for a new release, starting from the second launch. You can turn this off in Settings. An update downloads only when you choose it.
- **Speech models** - downloads a model from Hugging Face when you click its download button.
- **Transcription server** - sends audio to the server you enter, only if you choose one instead of a model on your computer.
- **Live checks and AI answers** - send transcript text to the provider you choose. Both are off by default.

## Code signing policy

Windows releases are not signed yet. The project plans to use free code signing provided by [SignPath.io](https://about.signpath.io/), with a certificate by [SignPath Foundation](https://signpath.org/). Signed files will come only from the [Release workflow](.github/workflows/release.yml) in this repository, and an approver confirms each release.

- Committers and reviewers: [code owners](CODEOWNERS)
- Approver: [karlis-balcers](https://github.com/karlis-balcers)
- Privacy policy: [Privacy](#privacy)

## Build from source

Packaged users can skip this section. Developers need current stable [Rust](https://rustup.rs/) and CMake. Cargo resolves Rust dependencies from `Cargo.lock`.

- macOS needs Xcode Command Line Tools. Install CMake with `brew install cmake`. Run `./run.sh`.
- Windows x64 needs Visual Studio Build Tools with **Desktop development with C++**, the Windows SDK, CMake and the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows) (CI uses 1.4.350.0). Open a new terminal so `VULKAN_SDK` is set and run `run_win.bat`.

The launchers prefer a local packaged app when available. Run `cargo run --release --locked` to build directly. For a no-device UI demo use `cargo run --release --locked -- --demo`.

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

Unit tests use synthetic samples, temporary folders and a loopback HTTP server. UI tests cover the minimum window, keyboard input, jumping to a transcript quote and delayed answers. The reset test holds an earlier request open, checks that the new meeting starts and verifies that muted speech and delayed results cannot leak into it.

After building the macOS package, run `cargo test --release --locked -- --ignored --nocapture` to check both models' language lists, echo cancellation, live drafts and saved turns after simulated Teams speaker changes. These tests use macOS speech synthesis and read no microphone input.

### Create a package

Run `./packaging/macos.sh` or `.\packaging\windows.ps1` on the target OS. Both build a release, verify both models, exercise offline inference with each and create a ZIP in `dist/`. On Windows, [Inno Setup 6](https://jrsoftware.org/isinfo.php) also builds an installer from [installer.iss](packaging/installer.iss). The ZIP leaves the models out. It has short text notes under their file names because the updater in v3.0.7 and v3.0.8 rejects a package without them. The optional `install.sh` and `install.ps1` scripts use a local ZIP if present, otherwise the latest checksummed release. They preserve the previous installation and refuse to interrupt a running meeting.

Run the packaged executable with `--smoke-test` to exercise both downloaded models with synthetic silence. To check CPU fallback, start a fresh process with `TRANSCRIBE_BACKENDS=cpu` and verify both models show **CPU**. Clear the variable to restore automatic selection. On Windows, use the app's device label to check the result because the release executable has no console.

### Automatic releases

Every push to `main`, including a merged pull request, runs checks and builds both packages on GitHub Actions. After both platforms pass tests and offline inference, the [Release workflow](.github/workflows/release.yml) installs, runs and removes the app with the Windows installer. It then publishes the installer, the two ZIPs, `SHA256SUMS` and generated release notes for that commit. Packaging pull requests and manual runs produce preview artifacts only.

The first Rust release starts at `v3.0.0`. The next release increments the highest stable tag's patch number, for example `v3.0.1`. To start a new minor or major series, raise the package version in `Cargo.toml` and update `Cargo.lock` together. The workflow stamps the version into its build copies of the Rust package and macOS bundle. Check the version at the bottom of **Settings**. Pushing an explicit stable `vMAJOR.MINOR.PATCH` tag also runs the release workflow.

For hardware testing, check real microphone and playback permissions on each OS, then mute, split, reset during speech, stop, and check both saved transcripts. Connect and disconnect headphones mid-recording, first with **System default**, then with a named device. Check both meters, the temporary device in **Details**, automatic return, and speech on both sides of each change in the same file. Repeat while muted and try Stop while reconnecting. On Windows, test Teams in compact and full view and Webex in the main meeting window. Have two participants alternate short phrases with and without a pause. Check the first and last words of each turn in the live transcript, clipboard and Markdown.

## License

[MIT](LICENSE). Third-party components keep their own licenses, see [NOTICES.txt](packaging/NOTICES.txt).
