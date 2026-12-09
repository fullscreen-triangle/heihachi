; Heihachi Studio: the Windows installer (Inno Setup 6).
;
;   iscc /DAppVersion=0.1.0 /DStage=<folder holding Heihachi Studio.exe [and okgg.exe]> heihachi-studio.iss
;
; Installs for the current user only (no administrator rights): the program to
; %LOCALAPPDATA%\Programs\Heihachi Studio, a Start-menu entry, optionally a
; desktop icon, and an entry in Apps & features to uninstall it. Projects and
; keys live in Documents\Heihachi Studio and are left alone by the uninstaller.
; Built by packaging/build-windows.ps1, locally or in the GitLab pipeline (.gitlab-ci.yml).

#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef Stage
  #define Stage "..\..\dist\stage"
#endif
#ifndef OutDir
  #define OutDir "..\..\dist"
#endif

[Setup]
AppId={{6E1F3B52-8A47-4C1D-9C55-2B7E0A9D4F31}
AppName=Heihachi Studio
AppVersion={#AppVersion}
AppPublisher=Heihachi
AppPublisherURL=https://github.com/fullscreen-triangle/heihachi/releases
DefaultDirName={localappdata}\Programs\Heihachi Studio
DefaultGroupName=Heihachi Studio
DisableProgramGroupPage=yes
DisableDirPage=yes
PrivilegesRequired=lowest
OutputDir={#OutDir}
OutputBaseFilename=HeihachiStudio-{#AppVersion}-windows-setup
SetupIconFile=..\..\assets\icon\heihachi.ico
UninstallDisplayIcon={app}\Heihachi Studio.exe
UninstallDisplayName=Heihachi Studio
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; a running studio holds its exe open; ask it to close
CloseApplications=yes
RestartApplications=no

[Tasks]
Name: "desktopicon"; Description: "Put an icon on the desktop"; GroupDescription: "Icons:"

[Files]
Source: "{#Stage}\Heihachi Studio.exe"; DestDir: "{app}"; Flags: ignoreversion
#if FileExists(AddBackslash(Stage) + "okgg.exe")
; the tag graph's individuator; the studio finds it beside itself
Source: "{#Stage}\okgg.exe"; DestDir: "{app}"; Flags: ignoreversion
#endif

[Icons]
Name: "{autoprograms}\Heihachi Studio"; Filename: "{app}\Heihachi Studio.exe"; WorkingDir: "{app}"; Comment: "Heihachi Studio: DAW, assistant and live mixes"
Name: "{autodesktop}\Heihachi Studio"; Filename: "{app}\Heihachi Studio.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\Heihachi Studio.exe"; Description: "Start Heihachi Studio"; Flags: nowait postinstall skipifsilent

[UninstallRun]
; stop a running studio so its files can be removed
Filename: "{sys}\taskkill.exe"; Parameters: "/IM ""Heihachi Studio.exe"" /F"; Flags: runhidden; RunOnceId: "StopStudio"

[Messages]
FinishedLabel=Heihachi Studio is installed. To keep it in the taskbar: open the Start menu, right-click Heihachi Studio and choose Pin to taskbar. It opens in your web browser.
