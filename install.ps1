# Per-user install with Start menu and desktop shortcuts.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$base = 'https://github.com/karlis-balcers/meeting-transcriptions/releases/latest/download'
$asset = 'MeetingTranscriptions-windows-x64.zip'
$parent = Join-Path $env:LOCALAPPDATA 'Programs'
$dest = Join-Path $parent 'MeetingTranscriptions'
$work = Join-Path $parent ("meeting-install-" + [guid]::NewGuid())
New-Item -ItemType Directory -Force -Path $work | Out-Null
try {
    $zip = Join-Path $work $asset
    if ($PSScriptRoot -and (Test-Path "$PSScriptRoot\dist\$asset")) {
        Copy-Item "$PSScriptRoot\dist\$asset" $zip
    } else {
        Invoke-WebRequest "$base/SHA256SUMS" -UseBasicParsing -OutFile "$work\SHA256SUMS"
        $hashes = Get-Content -Raw "$work\SHA256SUMS"
        $expected = ($hashes -split "`n" | Where-Object { $_.Trim().EndsWith("  $asset") }) -split '\s+' | Select-Object -First 1
        if ($expected -notmatch '^[0-9a-f]{64}$') { throw 'No checksum for this version.' }
        Invoke-WebRequest "$base/$asset" -OutFile $zip -UseBasicParsing
        if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $expected) { throw 'Download checksum failed.' }
    }
    $stage = Join-Path $work 'app'
    Expand-Archive $zip -DestinationPath $stage
    foreach ($file in @('MeetingTranscriptions.exe','parakeet-ultra-Q8_0.gguf','ggml-base.bin')) {
        if (-not (Test-Path "$stage\$file" -PathType Leaf)) { throw "Missing $file" }
    }
    if (Get-Process MeetingTranscriptions -ErrorAction SilentlyContinue) {
        throw 'Finish your meeting and quit the running app before updating.'
    }
    $backup = "$dest-previous-" + [guid]::NewGuid()
    if (Test-Path $dest) { Move-Item $dest $backup }
    try { Move-Item $stage $dest } catch {
        if (Test-Path $backup) { Move-Item $backup $dest }
        throw
    }
    $exe = Join-Path $dest 'MeetingTranscriptions.exe'
    $shell = New-Object -ComObject WScript.Shell
    foreach ($dir in @([Environment]::GetFolderPath('Programs'), [Environment]::GetFolderPath('Desktop'))) {
        $link = $shell.CreateShortcut((Join-Path $dir 'Meeting Transcriptions.lnk'))
        $link.TargetPath = $exe
        $link.WorkingDirectory = $dest
        $link.Save()
    }
    Start-Process $exe
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force
}
