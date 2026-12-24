@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo Dependency installation failed. Check that Python is installed and on PATH.
    pause
    exit /b 1
)
python -m pip install pyinstaller
if errorlevel 1 (
    echo.
    echo PyInstaller installation failed.
    pause
    exit /b 1
)
python -m PyInstaller --noconfirm --clean --onedir --windowed --name PhononDocumentReader --collect-all onnxruntime --collect-all tokenizers --add-data "flow_lm.onnx;." --add-data "mimi_decoder.onnx;." --add-data "tokenizer.json;." --add-data "config.json;." --add-data "bindx.json;." app.py
if errorlevel 1 (
    echo.
    echo Executable build failed. Review the error above.
    pause
    exit /b 1
)
echo.
echo Build complete: dist\PhononDocumentReader\PhononDocumentReader.exe
echo Keep the _internal folder next to the executable.
pause
