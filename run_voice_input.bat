@echo off
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\pythonw.exe" (
    echo Install the Python dependencies first. See README.md.
    pause
    exit /b 1
)
if exist "%~dp0voice_ssh_config" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" -m soninote_mic.voice_input --ssh-host soninote-nn --ssh-config "%~dp0voice_ssh_config" --correction-port 8766 %*
) else (
    start "" "%~dp0.venv\Scripts\pythonw.exe" -m soninote_mic.voice_input %*
)
