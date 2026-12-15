$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYINSTALLER_CONFIG_DIR = Join-Path $PSScriptRoot 'build\cache'
& .\.venv\Scripts\python.exe -X utf8 -m PyInstaller --noconfirm --onefile --windowed --noupx --name GuardianLock --icon assets/guardian.ico --add-data "assets/guardian.ico:assets" --add-data "assets/guardian.png:assets" --add-data "data/models/face_detection_yunet_2023mar.onnx:data/models" --add-data "data/models/face_recognition_sface_2021dec.onnx:data/models" --hidden-import pystray._win32 --specpath . GuardianGUI.pyw
if ($LASTEXITCODE) {throw 'PyInstaller failed'}
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /codepage:65001 /win32icon:assets/guardian.ico /out:dist/GuardianLock-Setup.exe /resource:dist/GuardianLock.exe,GuardianLock.exe Installer.cs
if ($LASTEXITCODE) {throw 'Installer compilation failed'}
