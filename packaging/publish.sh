#!/bin/bash
# Called only by the release job, after all packages and checksums pass.
set -euo pipefail

tag=${RELEASE_TAG:?}
repo=${GITHUB_REPOSITORY:?}
sha=${GITHUB_SHA:?}
[[ $tag =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]
[[ $(git rev-parse HEAD) == "$sha" ]]
files=(MeetingTranscriptions-macos-arm64.zip MeetingTranscriptions-windows-x64.zip MeetingTranscriptions-windows-x64-setup.exe)
(cd dist && sha256sum -- "${files[@]}" | diff -u SHA256SUMS -)
assets=("${files[@]/#/dist/}" dist/SHA256SUMS)

# Refuse to attach files to a different commit on a delayed or partial rerun.
if git show-ref --verify --quiet "refs/tags/$tag"; then
    if [[ $(git rev-parse "refs/tags/$tag^{commit}") != "$sha" ]]; then
        echo "$tag belongs to another commit. Rerun the whole workflow." >&2
        exit 1
    fi
else
    gh api --method POST "repos/$repo/git/refs" -f ref="refs/tags/$tag" -f sha="$sha" --silent
fi

if draft=$(gh release view "$tag" --repo "$repo" --json isDraft --jq .isDraft 2>/dev/null); then
    if [[ $draft == false ]]; then
        echo "$tag is already published."
        exit 0
    fi
    # A previous attempt may have stopped while uploading to a draft.
    [[ $draft == true ]]
    gh release upload "$tag" --repo "$repo" --clobber "${assets[@]}"
    gh release edit "$tag" --repo "$repo" --draft=false
else
    gh release create "$tag" --repo "$repo" --verify-tag --generate-notes \
        --title "Meeting Transcriptions $tag" "${assets[@]}"
fi
