@echo off
setlocal
cd /d "%~dp0"
if not exist ".retina\dense-env\Scripts\python.exe" (
  echo Retina AI ortamı bulunamadı. README.md dosyasındaki çevrimdışı kurulumu uygulayın.
  exit /b 1
)
".retina\dense-env\Scripts\python.exe" -X utf8 -m backend.launcher %*
