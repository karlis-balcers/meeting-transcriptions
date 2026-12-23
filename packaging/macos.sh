#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release --locked
bin=target/release/meeting-transcriptions
app=dist/MeetingTranscriptions.app
resources="$app/Contents/Resources"
mkdir -p "$resources" "$app/Contents/MacOS"
cp packaging/Info.plist "$app/Contents/"
cp "$bin" "$app/Contents/MacOS/MeetingTranscriptions"
cp packaging/NOTICES.txt "$resources/"
# ICNS element ic08 contains the original 256x256 PNG.
perl -0777 -ne 'print "icns", pack("N",16+length), "ic08", pack("N",8+length), $_' packaging/icon.png > "$resources/icon.icns"
"$bin" --prepare-model target/Resources
models=(parakeet-ultra-Q8_0.gguf ggml-base.bin)
# The updater in v3.0.7 and v3.0.8 rejects a package without these two names.
# Users download the real models in the app. Replace any left by an old build.
for file in "${models[@]}"; do
    rm -f "$resources/$file"
    echo "The app downloads this speech model when you ask for it." > "$resources/$file"
done
plutil -lint "$app/Contents/Info.plist"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
# Run the package like a new user who has just downloaded both models.
home=$(mktemp -d)
trap 'rm -rf "$home"' EXIT
settings="$home/Library/Application Support/MeetingTranscriptions"
mkdir -p "$settings"
for file in "${models[@]}"; do ln -s "$PWD/target/Resources/$file" "$settings/$file"; done
HOME="$home" "$app/Contents/MacOS/MeetingTranscriptions" --smoke-test
arch=$(uname -m)
[ "$arch" != x86_64 ] || arch=x64
ditto -c -k --keepParent "$app" "dist/MeetingTranscriptions-macos-$arch.zip"
