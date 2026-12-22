@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting paper-qa ...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" %*
echo.
echo Server stopped. Press any key to close.
pause >nul
