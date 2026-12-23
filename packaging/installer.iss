; Per-user Windows installer. It needs no administrator rights, and the folder
; stays writable for updates inside the app. Built by windows.ps1 from the
; executable in dist\windows, which also provides the version.
#define Exe "MeetingTranscriptions.exe"
#define Source SourcePath + "\..\dist\windows\" + Exe

[Setup]
; Never change AppId. Windows uses it to find the installed version.
AppId={{6B0C2B5E-7C0D-4E0B-9C55-3A1D1C6F7E42}
AppName=Meeting Transcriptions
AppVersion={#GetStringFileInfo(Source, PRODUCT_VERSION)}
AppPublisher=Meeting Transcriptions contributors
AppPublisherURL=https://github.com/karlis-balcers/meeting-transcriptions
VersionInfoVersion={#GetVersionNumbersString(Source)}
; Created by the app while it is open. Setup asks the user to close it first,
; so it never interrupts a recording.
AppMutex=MeetingTranscriptions
CloseApplications=no
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
; install.ps1 uses the same folder and shortcut names.
DefaultDirName={localappdata}\Programs\MeetingTranscriptions
DisableProgramGroupPage=yes
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\{#Exe}
WizardStyle=modern
SolidCompression=yes
OutputDir=..\dist
OutputBaseFilename=MeetingTranscriptions-windows-x64-setup

[Tasks]
Name: desktop; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked

[Files]
Source: "{#Source}"; DestDir: "{app}"; Flags: ignoreversion
Source: "NOTICES.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Meeting Transcriptions"; Filename: "{app}\{#Exe}"; WorkingDir: "{app}"
Name: "{autodesktop}\Meeting Transcriptions"; Filename: "{app}\{#Exe}"; WorkingDir: "{app}"; Tasks: desktop

[Run]
Filename: "{app}\{#Exe}"; Description: "{cm:LaunchProgram,Meeting Transcriptions}"; Flags: nowait postinstall skipifsilent

[Code]
const
  Parakeet = 'parakeet-ultra-Q8_0.gguf';
  Whisper = 'ggml-base.bin';

// Each update inside the app leaves the version before it in a backup folder.
procedure DeleteBackups(App: String);
var
  Backup: TFindRec;
  Dir: String;
begin
  if not FindFirst(App + 'MeetingTranscriptions-previous-*', Backup) then
    exit;
  try
    repeat
      Dir := App + Backup.Name + '\';
      DeleteFile(Dir + '{#Exe}');
      DeleteFile(Dir + 'NOTICES.txt');
      DeleteFile(Dir + Parakeet);
      DeleteFile(Dir + Whisper);
      // Keeps a folder where someone has added other files.
      RemoveDir(Dir);
    until not FindNext(Backup);
  finally
    FindClose(Backup);
  end;
end;

procedure CurUninstallStepChanged(Step: TUninstallStep);
var
  App, Data: String;
begin
  if Step = usUninstall then
  begin
    App := ExpandConstant('{app}\');
    DeleteBackups(App);
    // Versions up to v3.0.8 had the models next to the app.
    DeleteFile(App + Parakeet);
    DeleteFile(App + Whisper);
  end;
  if Step = usPostUninstall then
  begin
    Data := ExpandConstant('{userappdata}\MeetingTranscriptions\');
    if (FileExists(Data + Parakeet) or FileExists(Data + Whisper))
      and (SuppressibleMsgBox('Also delete the downloaded speech models? Your settings, speaker profiles and transcripts stay.',
        mbConfirmation, MB_YESNO, IDNO) = IDYES) then
    begin
      DeleteFile(Data + Parakeet);
      DeleteFile(Data + Whisper);
    end;
  end;
end;
