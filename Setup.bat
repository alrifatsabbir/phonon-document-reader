@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Dependency installation failed. Check that Python is installed and on PATH.
    pause
    exit /b 1
)
echo.
echo Setup complete. Double-click Start App.bat to open the app.
echo To package the Windows app, run Build EXE.bat.
pause
