@echo off
cd /d "%~dp0"
if exist "%~dp0dist\PhononDocumentReader\PhononDocumentReader.exe" (
    start "" "%~dp0dist\PhononDocumentReader\PhononDocumentReader.exe"
) else (
    python app.py
    if errorlevel 1 pause
)
