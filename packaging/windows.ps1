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
# The models next to the executable are for local runs and the check above.
# Users download them in the app, but the updater in v3.0.7 and v3.0.8 rejects
# a package without these two names.
$notes = New-Item -ItemType Directory -Force -Path 'dist\notes'
$files = @($exe, (Join-Path $dir.FullName 'NOTICES.txt'))
foreach ($name in @('parakeet-ultra-Q8_0.gguf', 'ggml-base.bin')) {
    $note = Join-Path $notes.FullName $name
    Set-Content -Path $note -Value 'The app downloads this speech model when you ask for it.'
    $files += $note
}
Compress-Archive -Path $files -DestinationPath 'dist\MeetingTranscriptions-windows-x64.zip' -Force

$inno = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (Test-Path $inno) {
    & $inno /Qp 'packaging\installer.iss'
    if ($LASTEXITCODE) { throw 'Installer build failed' }
} elseif ($env:CI) {
    throw 'Inno Setup 6 is missing'
} else {
    Write-Warning 'Skipped the installer. Install Inno Setup 6 to build it.'
}
