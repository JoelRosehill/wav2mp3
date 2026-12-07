@echo off
rem Drag WAV files or folders onto this file to convert them to 192 kbps MP3.
setlocal
where python >nul 2>nul
if errorlevel 1 (
    echo Python 3 was not found on PATH.
    echo Install it from https://www.python.org/downloads/ and try again.
    pause
    exit /b 1
)
python "%~dp0wav2mp3.py" %*
echo.
pause
