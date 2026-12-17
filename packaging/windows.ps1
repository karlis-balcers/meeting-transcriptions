$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot\.."
cargo build --release --locked
if ($LASTEXITCODE) { throw 'Cargo build failed' }

$dir = New-Item -ItemType Directory -Force -Path 'dist\windows'
$exe = Join-Path $dir.FullName 'MeetingTranscriptions.exe'
Copy-Item 'target\release\meeting-transcriptions.exe' $exe -Force
Copy-Item 'packaging\NOTICES.txt' $dir.FullName -Force
# A GUI executable returns control to PowerShell immediately unless explicitly waited for.
$prepare = Start-Process $exe -ArgumentList '--prepare-model dist\windows' -Wait -PassThru
if ($prepare.ExitCode) { throw 'Speech model download or verification failed' }
$check = Start-Process $exe -ArgumentList '--smoke-test' -Wait -PassThru
if ($check.ExitCode) { throw 'Packaged speech model failed to run' }
$files = @(
    $exe
    Join-Path $dir.FullName 'parakeet-ultra-Q8_0.gguf'
    Join-Path $dir.FullName 'ggml-base.bin'
    Join-Path $dir.FullName 'NOTICES.txt'
)
Compress-Archive -Path $files -DestinationPath 'dist\MeetingTranscriptions-windows-x64.zip' -Force
