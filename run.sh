#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
app=dist/MeetingTranscriptions.app/Contents/MacOS/MeetingTranscriptions
if [ -x "$app" ] && [ -z "$(find src Cargo.toml Cargo.lock -newer "$app" -print -quit)" ]; then
    exec "$app" "$@"
fi
export PATH="$HOME/.cargo/bin:$PATH"
for tool in cargo cmake clang; do
    if ! command -v "$tool" >/dev/null; then
        echo "Missing $tool for a source build. Use the prebuilt app or see README.md for build tools." >&2
        exit 1
    fi
done
exec cargo run --release --locked -- "$@"
