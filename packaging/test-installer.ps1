# Installs, runs and removes the app for the current user. It would replace a
# real installation, so it runs only on GitHub Actions.
$ErrorActionPreference = 'Stop'
if (-not $env:GITHUB_ACTIONS) { throw 'Run this only on a disposable GitHub runner.' }
Set-Location "$PSScriptRoot\.."

$setup = (Resolve-Path 'dist\MeetingTranscriptions-windows-x64-setup.exe').Path
$app = Join-Path $env:LOCALAPPDATA 'Programs\MeetingTranscriptions'
$exe = Join-Path $app 'MeetingTranscriptions.exe'
$data = Join-Path $env:APPDATA 'MeetingTranscriptions'
$shortcut = Join-Path ([Environment]::GetFolderPath('Programs')) 'Meeting Transcriptions.lnk'
$entry = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{6B0C2B5E-7C0D-4E0B-9C55-3A1D1C6F7E42}_is1'
$models = @('parakeet-ultra-Q8_0.gguf', 'ggml-base.bin')

function Assert($ok, $message) { if (-not $ok) { throw $message } }
function Run($file, $arguments) {
    (Start-Process $file -ArgumentList $arguments -Wait -PassThru).ExitCode
}
$silent = '/VERYSILENT /SUPPRESSMSGBOXES /NORESTART'

# The app holds this mutex while it is open.
$open = [Threading.Mutex]::new($false, 'MeetingTranscriptions')
Assert ((Run $setup $silent) -ne 0) 'Setup did not stop for an open app'
Assert (-not (Test-Path $exe)) 'Setup installed over an open app'
$open.Dispose()

Assert ((Run $setup $silent) -eq 0) 'Setup failed'
Assert ((Test-Path $exe) -and (Test-Path $shortcut)) 'Missing app or shortcut'
$version = (Get-Item $exe).VersionInfo
Assert ($version.ProductName -eq 'Meeting Transcriptions') 'Missing product name'
Assert ((Get-ItemProperty $entry).DisplayVersion -eq $version.ProductVersion) 'Wrong version'

# Run it like a user who has downloaded both models.
New-Item -ItemType Directory -Force -Path $data | Out-Null
foreach ($model in $models) {
    Copy-Item "dist\windows\$model" $data
}
Assert ((Run $exe '--smoke-test') -eq 0) 'The installed app failed to run'

# Installing again keeps files that are not part of the package. Backups from
# updates go away with the app, unless someone has added other files.
$backups = @('MeetingTranscriptions-previous-a', 'MeetingTranscriptions-previous-b')
foreach ($backup in $backups) {
    New-Item -ItemType Directory -Path (Join-Path $app $backup) | Out-Null
    Copy-Item $exe (Join-Path $app $backup)
}
$notes = Join-Path $app "$($backups[1])\notes.txt"
Set-Content $notes 'mine'
Assert ((Run $setup $silent) -eq 0) 'Installing again failed'
Assert (Test-Path $notes) 'Installing again deleted a file'

Assert ((Run (Join-Path $app 'unins000.exe') $silent) -eq 0) 'Uninstall failed'
# The uninstaller finishes in a copy of itself.
$left = @()
foreach ($i in 1..60) {
    $left = @(Get-ChildItem $app -Recurse -File -ErrorAction SilentlyContinue)
    if ($left.Count -eq 1 -and -not (Test-Path $entry)) { break }
    Start-Sleep -Milliseconds 500
}
Assert ($left.Count -eq 1 -and $left[0].FullName -eq $notes) "Left behind: $($left.FullName)"
Assert (-not (Test-Path $entry) -and -not (Test-Path $shortcut)) 'Uninstall left an entry or shortcut'
Assert (Test-Path (Join-Path $data $models[0])) 'A silent uninstall deleted a speech model'
Write-Host 'Installer OK'
