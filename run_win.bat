@echo off
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.cargo\bin;%ProgramFiles%\CMake\bin;%ProgramFiles%\LLVM\bin;%PATH%"
if exist "dist\windows\MeetingTranscriptions.exe" (
    start "" "dist\windows\MeetingTranscriptions.exe" %*
    exit /b
)
where cargo >nul 2>nul || goto :missing
where cmake >nul 2>nul || goto :missing
cargo run --release --locked -- %*
if errorlevel 1 pause
exit /b
:missing
echo Use the prebuilt app or see README.md for Rust, CMake and Visual Studio build tools.
pause
exit /b 1
