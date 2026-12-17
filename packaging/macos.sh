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
cp target/Resources/{parakeet-ultra-Q8_0.gguf,ggml-base.bin} "$resources/"
chmod 644 "$resources"/{parakeet-ultra-Q8_0.gguf,ggml-base.bin}
plutil -lint "$app/Contents/Info.plist"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
"$app/Contents/MacOS/MeetingTranscriptions" --smoke-test
arch=$(uname -m)
[ "$arch" != x86_64 ] || arch=x64
ditto -c -k --keepParent "$app" "dist/MeetingTranscriptions-macos-$arch.zip"
