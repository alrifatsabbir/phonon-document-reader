# Phonon Document Reader

A local Windows text-to-speech app that turns documents into WAV audio using the Phonon 4.5M English ONNX model.

## Features

- Open PDF, DOCX, or TXT documents from a desktop interface
- Choose from nine built-in English voices; Tilly is the default
- Save speech as mono 24 kHz WAV
- Run document extraction and model inference on your PC; document contents are not uploaded

## Download the Windows app

Download the Windows release ZIP and extract the complete `PhononDocumentReader` folder. Double-click `PhononDocumentReader.exe` to launch the app. Python is not required to run a packaged release.

Keep the `_internal` folder beside the executable. It contains the ONNX models and runtime libraries; the executable will not work if separated from that folder.

In the app, choose a document, select a voice, click **Generate WAV**, and choose where to save the audio.

## Run from source

The source version requires Windows and Python. Keep the model files listed below in the project folder.

1. Double-click `Setup.bat` to install the Python dependencies.
2. Double-click `Start App.bat` to open the desktop app.

To build a packaged Windows app yourself, double-click `Build EXE.bat`. The output is created in `dist/PhononDocumentReader/`. ZIP that entire folder to distribute it.

## Supported documents

| Format | Support |
| --- | --- |
| PDF | PDFs with selectable text |
| DOCX | Word documents, including table text |
| TXT | UTF-8 text files |

Scanned or image-only PDFs are not supported because the app does not include OCR. Legacy `.doc` files are not supported. The model is designed for English speech.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Windows desktop interface and document text extraction |
| `speak.py` | ONNX model inference and WAV generation |
| `flow_lm.onnx`, `mimi_decoder.onnx` | Phonon speech-generation model |
| `tokenizer.json`, `config.json`, `bindx.json` | Tokenizer, model configuration, and model manifest |
| `requirements.txt` | Python runtime dependencies |
| `Setup.bat`, `Start App.bat` | Install dependencies and launch from source |
| `Build EXE.bat` | Package the Windows app with its model files |

The ONNX model files are approximately 17 MB and 11 MB. Commit them with the source so that a clone contains everything needed to run or build the app.

Do not commit `dist/` or `build/` to the source repository. Share the packaged app as a ZIP attached to a GitHub Release instead. Generated WAV files, virtual environments, Python bytecode, and PyInstaller build files are excluded by `.gitignore`. The downloaded model pack's `gitattributes` file is not needed.

## License and attribution

The original application source code is covered by the project-specific Non-Commercial License in `LICENSE`. It does not relicense the model or third-party dependencies.

The model is based on [Gradium's Phonon 4.5M English nine-voice model](https://huggingface.co/gradium/phonon-4.5m-en-9voices), distributed here through the [BindX ONNX pack](https://huggingface.co/bindx-dev/phonon-4.5m-en-9voices). The model files are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) and may be used only for non-commercial purposes. If you redistribute the model files or a packaged app containing them, retain the model attribution and license and identify the ONNX conversion as a modification.

Both the project code license and the model license restrict commercial use. The project-specific license is not an OSI-approved Open Source License and has not been legally reviewed. Third-party dependencies remain under their respective licenses.
