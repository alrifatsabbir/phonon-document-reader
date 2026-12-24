import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from tokenizers import Tokenizer


MODEL_DIR = Path(__file__).resolve().parent


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def empty_flow_cache(session):
    cache = {}
    for item in session.get_inputs():
        if item.name.startswith("past_key_values."):
            shape = [1, 4, 0, 64]
            cache[item.name] = np.zeros(shape, dtype=np.float32)
    return cache


def empty_decoder_state(session):
    state = {}
    for item in session.get_inputs():
        if item.name == "past_offset":
            state[item.name] = np.zeros((1,), dtype=np.int64)
        elif item.name.startswith("past_key_values."):
            state[item.name] = np.zeros((1, 2, 0, 64), dtype=np.float32)
        elif item.name.startswith("past_conv."):
            state[item.name] = np.zeros(item.shape, dtype=np.float32)
    return state


def state_from_outputs(outputs):
    state = {}
    for name, value in outputs.items():
        if name.startswith("present."):
            state[name.replace("present.", "past_key_values.", 1)] = value
        elif name.startswith("present_conv."):
            state[name.replace("present_conv.", "past_conv.", 1)] = value
        elif name == "present_offset":
            state["past_offset"] = value
    return state


def clean_text(text):
    text = " ".join(text.split())
    if not text:
        raise ValueError("Text must not be empty.")
    text = text[0].upper() + text[1:]
    if text[-1].isalnum():
        text += "."
    return text


def voice_index(name, manifest, config):
    values = next(
        conditioner["lut"]["possible_values"]
        for conditioner in config["conditioners"]
        if conditioner["name"] == "voice_name"
    )
    for voice in manifest["embedded_voices"]:
        short_name = voice["name"].split(" (", 1)[0]
        if short_name.casefold() == name.casefold() or voice["id"] == name:
            return values.index(voice["id"])
    available = ", ".join(voice["name"] for voice in manifest["embedded_voices"])
    raise ValueError(f"Unknown voice {name!r}. Choose from: {available}")


def split_text(text, max_chars=600):
    text = " ".join(text.split())
    if not text:
        raise ValueError("The document contains no readable text.")

    segments = []
    current = ""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    for sentence in sentences:
        words = sentence.split()
        while words:
            part = []
            while words and len(" ".join(part + [words[0]])) <= max_chars:
                part.append(words.pop(0))
            if not part:
                part.append(words.pop(0))
            piece = " ".join(part)
            if current and len(current) + len(piece) + 1 > max_chars:
                segments.append(current)
                current = piece
            elif current:
                current = f"{current} {piece}"
            else:
                current = piece
    if current:
        segments.append(current)
    return segments


class PhononTTS:
    def __init__(self):
        self.manifest = load_json(MODEL_DIR / "bindx.json")
        self.config = load_json(MODEL_DIR / "config.json")
        self.tokenizer = Tokenizer.from_file(
            str(MODEL_DIR / self.manifest["entry_points"]["tokenizer"])
        )
        self.flow = ort.InferenceSession(
            str(MODEL_DIR / self.manifest["entry_points"]["flow_lm"]),
            providers=["CPUExecutionProvider"],
        )
        self.decoder = ort.InferenceSession(
            str(MODEL_DIR / self.manifest["entry_points"]["mimi_decoder"]),
            providers=["CPUExecutionProvider"],
        )
        self.flow_output_names = [item.name for item in self.flow.get_outputs()]
        self.decoder_output_names = [item.name for item in self.decoder.get_outputs()]

    @property
    def voices(self):
        return [
            voice["name"].split(" (", 1)[0]
            for voice in self.manifest["embedded_voices"]
        ]

    def generate_audio(self, text, voice_name):
        normalized = clean_text(text)
        token_ids = self.tokenizer.encode(
            normalized,
            add_special_tokens=False,
        ).ids
        if not token_ids:
            raise ValueError("The tokenizer produced no tokens.")

        voice_id = voice_index(voice_name, self.manifest, self.config)
        flow_state = empty_flow_cache(self.flow)
        flow_inputs = {
            "text_ids": np.asarray([token_ids], dtype=np.int64),
            "voice_name": np.asarray([voice_id], dtype=np.int64),
            "latent": np.zeros(
                (1, 0, self.config["flow_lm"]["ldim"]),
                dtype=np.float32,
            ),
            "noise": np.zeros(
                (1, self.config["flow_lm"]["ldim"]),
                dtype=np.float32,
            ),
            "num_speakers": np.asarray([1], dtype=np.int64),
            "duration_delta": np.asarray([0.0], dtype=np.float32),
            **flow_state,
        }
        prompt_outputs = dict(
            zip(self.flow_output_names, self.flow.run(None, flow_inputs))
        )
        flow_state = state_from_outputs(prompt_outputs)

        decoder_state = empty_decoder_state(self.decoder)
        audio_chunks = []
        temperature = float(self.config["temp"])
        eos_threshold = float(self.manifest["eos_threshold"])
        frame_rate = float(self.config["mimi"]["frame_rate"])
        rng = np.random.default_rng()
        latent = np.full(
            (1, 1, self.config["flow_lm"]["ldim"]),
            np.nan,
            dtype=np.float32,
        )
        countdown = None
        max_frames = math.ceil((len(token_ids) / 3 + 2) * frame_rate)
        short_text = len(normalized.split()) <= 4

        for _ in range(max_frames):
            flow_inputs = {
                "text_ids": np.zeros((1, 0), dtype=np.int64),
                "voice_name": np.asarray([voice_id], dtype=np.int64),
                "latent": latent,
                "noise": rng.normal(
                    0.0,
                    math.sqrt(temperature),
                    (1, self.config["flow_lm"]["ldim"]),
                ).astype(np.float32),
                "num_speakers": np.asarray([1], dtype=np.int64),
                "duration_delta": np.asarray([0.0], dtype=np.float32),
                **flow_state,
            }
            flow_outputs = dict(
                zip(self.flow_output_names, self.flow.run(None, flow_inputs))
            )
            latent = flow_outputs["latent_out"].reshape(
                1, 1, self.config["flow_lm"]["ldim"]
            )
            flow_state = state_from_outputs(flow_outputs)

            decoder_inputs = {"latent": latent, **decoder_state}
            decoder_outputs = dict(
                zip(
                    self.decoder_output_names,
                    self.decoder.run(None, decoder_inputs),
                )
            )
            audio_chunks.append(decoder_outputs["audio"].reshape(-1))
            decoder_state = state_from_outputs(decoder_outputs)

            if countdown is None and float(
                flow_outputs["eos_logit"].reshape(-1)[0]
            ) > eos_threshold:
                countdown = 3 if short_text else 1
            if countdown is not None:
                if countdown == 0:
                    break
                countdown -= 1

        if not audio_chunks:
            raise RuntimeError("The model generated no audio.")
        return np.concatenate(audio_chunks)

    def generate_document(self, text, output_path, voice_name, progress_callback=None):
        segments = split_text(text)
        audio_chunks = []
        for index, segment in enumerate(segments, start=1):
            audio_chunks.append(self.generate_audio(segment, voice_name))
            if index < len(segments):
                audio_chunks.append(
                    np.zeros(
                        int(self.manifest["sample_rate"] * 0.2),
                        dtype=np.float32,
                    )
                )
            if progress_callback is not None:
                progress_callback(index, len(segments))

        audio = np.concatenate(audio_chunks)
        sf.write(output_path, audio, int(self.manifest["sample_rate"]))


def generate(text, output_path, voice_name):
    engine = PhononTTS()
    audio = engine.generate_audio(text, voice_name)
    sf.write(output_path, audio, int(engine.manifest["sample_rate"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("text")
    parser.add_argument("-o", "--output", default="speech.wav")
    parser.add_argument(
        "--voice",
        default="Tilly",
        help="Voice name or voice ID from bindx.json.",
    )
    args = parser.parse_args()
    generate(args.text, args.output, args.voice)


if __name__ == "__main__":
    main()
