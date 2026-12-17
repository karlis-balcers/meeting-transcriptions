#!/bin/bash
# Install from a local build if present, otherwise from a checksummed release.
set -euo pipefail
if [ "$(uname -s)" != Darwin ]; then echo "Use install.ps1 on Windows." >&2; exit 1; fi
arch=$(uname -m)
[ "$arch" != x86_64 ] || arch=x64
zip="MeetingTranscriptions-macos-$arch.zip"
base=https://github.com/karlis-balcers/meeting-transcriptions/releases/latest/download
dest="$HOME/Applications"
mkdir -p "$dest"
work=$(mktemp -d "$dest/.meeting-install.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "$(dirname "${BASH_SOURCE[0]}")/dist/$zip" ]; then
    cp "$(dirname "${BASH_SOURCE[0]}")/dist/$zip" "$work/$zip"
else
    curl -fLsS "$base/SHA256SUMS" -o "$work/SHA256SUMS"
    curl -fL --progress-bar "$base/$zip" -o "$work/$zip"
    (cd "$work" && awk -v file="$zip" '$2 == file { print }' SHA256SUMS | shasum -a 256 -c -)
fi
ditto -x -k "$work/$zip" "$work"
app=MeetingTranscriptions.app
codesign --verify --strict "$work/$app"
test -f "$work/$app/Contents/Resources/parakeet-ultra-Q8_0.gguf"
test -f "$work/$app/Contents/Resources/ggml-base.bin"
if pgrep -x MeetingTranscriptions >/dev/null; then
    echo "Finish your meeting and quit the running app before updating." >&2
    exit 1
fi
backup="$dest/MeetingTranscriptions-previous-$(date +%Y%m%d%H%M%S).app"
if [ -e "$dest/$app" ]; then
    test ! -e "$backup"
    mv "$dest/$app" "$backup"
fi
if ! mv "$work/$app" "$dest/$app"; then
    if [ -e "$backup" ]; then mv "$backup" "$dest/$app"; fi
    exit 1
fi
echo "Installed $dest/$app"
open "$dest/$app"
