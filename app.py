import threading
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import tkinter as tk

from docx import Document
from pypdf import PdfReader

from speak import PhononTTS, load_json


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MODEL_DIR = Path(__file__).resolve().parent


def extract_text(path):
    suffix = path.suffix.casefold()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if not text.strip():
            raise ValueError(
                "No selectable text was found in this PDF. Scanned PDFs need OCR, "
                "which this app does not currently include."
            )
        return text
    if suffix == ".docx":
        document = Document(str(path))
        paragraphs = [paragraph.text for paragraph in document.paragraphs]
        tables = [
            " ".join(cell.text for cell in row.cells)
            for table in document.tables
            for row in table.rows
        ]
        text = "\n".join(paragraphs + tables)
    elif suffix == ".txt":
        text = path.read_text(encoding="utf-8-sig")
    else:
        raise ValueError("Choose a PDF, DOCX, or TXT file.")

    if not text.strip():
        raise ValueError("This file does not contain readable text.")
    return text


class DocumentReaderApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Phonon Document Reader")
        self.root.geometry("620x390")
        self.root.minsize(560, 350)
        self.root.configure(background="#f4f3ef")
        self.input_path = None
        manifest = load_json(MODEL_DIR / "bindx.json")
        self.voices = [
            voice["name"].split(" (", 1)[0]
            for voice in manifest["embedded_voices"]
        ]
        default_voice = next(
            voice["name"].split(" (", 1)[0]
            for voice in manifest["embedded_voices"]
            if voice.get("default")
        )

        style = ttk.Style()
        style.configure("TFrame", background="#f4f3ef")
        style.configure("TLabel", background="#f4f3ef", foreground="#20231f")
        style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"))
        style.configure("Hint.TLabel", foreground="#62665f")
        style.configure("TButton", font=("Segoe UI", 10), padding=(12, 8))
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))

        container = ttk.Frame(root, padding=28)
        container.pack(fill="both", expand=True)

        ttk.Label(
            container,
            text="Document Reader",
            style="Title.TLabel",
        ).pack(anchor="w")
        ttk.Label(
            container,
            text="Turn a PDF, DOCX, or TXT file into spoken audio.",
            style="Hint.TLabel",
        ).pack(anchor="w", pady=(5, 22))

        self.choose_button = ttk.Button(
            container,
            text="Choose a document",
            command=self.choose_file,
        )
        self.choose_button.pack(anchor="w")

        self.file_label = ttk.Label(
            container,
            text="No document selected",
            style="Hint.TLabel",
            wraplength=540,
        )
        self.file_label.pack(anchor="w", pady=(10, 22))

        voice_row = ttk.Frame(container)
        voice_row.pack(fill="x", pady=(0, 20))
        ttk.Label(voice_row, text="Voice").pack(side="left")
        self.voice_var = tk.StringVar(value=default_voice)
        self.voice_box = ttk.Combobox(
            voice_row,
            textvariable=self.voice_var,
            values=self.voices,
            state="readonly",
            width=18,
        )
        self.voice_box.pack(side="left", padx=(14, 0))

        self.generate_button = ttk.Button(
            container,
            text="Generate WAV",
            style="Accent.TButton",
            command=self.generate,
        )
        self.generate_button.pack(anchor="w")

        self.progress = ttk.Progressbar(
            container,
            mode="determinate",
            maximum=100,
        )
        self.progress.pack(fill="x", pady=(22, 8))
        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(
            container,
            textvariable=self.status_var,
            style="Hint.TLabel",
            wraplength=540,
        ).pack(anchor="w")

    def choose_file(self):
        filename = filedialog.askopenfilename(
            title="Choose a document",
            filetypes=[
                ("Supported documents", "*.pdf *.docx *.txt"),
                ("PDF files", "*.pdf"),
                ("Word documents", "*.docx"),
                ("Text files", "*.txt"),
            ],
        )
        if not filename:
            return
        self.input_path = Path(filename)
        self.file_label.configure(text=str(self.input_path))
        self.status_var.set("Document selected. Choose Generate WAV to continue.")
        self.progress.configure(value=0)

    def generate(self):
        if self.input_path is None:
            messagebox.showwarning(
                "Choose a document",
                "Select a PDF, DOCX, or TXT file first.",
                parent=self.root,
            )
            return
        if self.input_path.suffix.casefold() not in SUPPORTED_EXTENSIONS:
            messagebox.showerror(
                "Unsupported file",
                "Choose a PDF, DOCX, or TXT file.",
                parent=self.root,
            )
            return

        output_name = f"{self.input_path.stem}_speech.wav"
        output_path = filedialog.asksaveasfilename(
            title="Save spoken audio",
            initialdir=str(self.input_path.parent),
            initialfile=output_name,
            defaultextension=".wav",
            filetypes=[("WAV audio", "*.wav")],
        )
        if not output_path:
            return
        output_path = Path(output_path)
        if output_path.suffix.casefold() != ".wav":
            output_path = output_path.with_suffix(".wav")

        self.set_busy(True)
        self.progress.configure(value=0)
        self.status_var.set("Reading document and loading the voice model...")
        thread = threading.Thread(
            target=self.run_generation,
            args=(self.input_path, output_path, self.voice_var.get()),
            daemon=True,
        )
        thread.start()

    def run_generation(self, input_path, output_path, voice_name):
        try:
            text = extract_text(input_path)
            engine = PhononTTS()
            engine.generate_document(
                text,
                output_path,
                voice_name,
                progress_callback=lambda current, total: self.root.after(
                    0,
                    self.update_progress,
                    current,
                    total,
                ),
            )
        except Exception as error:
            self.root.after(0, self.show_error, str(error))
            return
        self.root.after(0, self.show_complete, output_path)

    def update_progress(self, current, total):
        self.progress.configure(value=current * 100 / total)
        self.status_var.set(f"Generating audio: part {current} of {total}")

    def show_error(self, error):
        self.set_busy(False)
        self.status_var.set("Could not generate the audio.")
        messagebox.showerror("Generation failed", error, parent=self.root)

    def show_complete(self, output_path):
        self.set_busy(False)
        self.progress.configure(value=100)
        self.status_var.set(f"Saved audio to {output_path}")
        messagebox.showinfo(
            "Audio ready",
            f"Your WAV file was saved here:\n{output_path}",
            parent=self.root,
        )

    def set_busy(self, busy):
        button_state = "disabled" if busy else "normal"
        voice_state = "disabled" if busy else "readonly"
        self.choose_button.configure(state=button_state)
        self.generate_button.configure(state=button_state)
        self.voice_box.configure(state=voice_state)


def main():
    root = tk.Tk()
    DocumentReaderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

# Created by alrifatsabbir
