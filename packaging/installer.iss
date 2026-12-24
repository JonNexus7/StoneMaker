; Inno Setup script for the StoneMaker Windows installer.
; Build (after PyInstaller has made dist\StoneMaker):  ISCC /DAppVersion=0.5.0 packaging\installer.iss
; Installs for the current user only (no admin rights needed) into %LOCALAPPDATA%\Programs\StoneMaker,
; adds Start menu entries, an optional desktop shortcut and an uninstaller. Settings in %APPDATA%\StoneMaker are kept.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{97867F37-8FA1-462D-BD80-A07F201F12EA}
AppName=StoneMaker
AppVersion={#AppVersion}
AppVerName=StoneMaker {#AppVersion}
AppPublisher=StoneMaker (open source)
AppPublisherURL=https://github.com/JonNexus7/StoneMaker
AppSupportURL=https://github.com/JonNexus7/StoneMaker/issues
DefaultDirName={autopf}\StoneMaker
DefaultGroupName=StoneMaker
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputDir=..\dist
OutputBaseFilename=StoneMaker-Setup
SetupIconFile=..\stonemaker\gui\icon.ico
UninstallDisplayIcon={app}\StoneMaker.exe
LicenseFile=..\LICENSE
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; the app holds this mutex while it runs (gui/app.py): Setup and Uninstall then ask for StoneMaker to be closed
; before going on, rather than trying (and sometimes failing) to close it and its helper processes themselves
AppMutex=StoneMakerRunning
CloseApplications=no

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "..\dist\StoneMaker\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[InstallDelete]
; clear the previous version's bundled libraries so an update never mixes old and new files
Type: filesandordirs; Name: "{app}\_internal"

[Icons]
; AppUserModelID must match the one the app sets for its window (gui/app.py), or Windows treats the running
; window and the shortcut (or a pinned taskbar button) as different apps and can show a blank icon
Name: "{autoprograms}\StoneMaker"; Filename: "{app}\StoneMaker.exe"; AppUserModelID: "StoneMaker.App"
Name: "{autodesktop}\StoneMaker"; Filename: "{app}\StoneMaker.exe"; AppUserModelID: "StoneMaker.App"; Tasks: desktopicon

[Run]
Filename: "{app}\StoneMaker.exe"; Description: "Start StoneMaker now"; Flags: nowait postinstall skipifsilent
