"""Wake word training utilities for custom 'Lina' wake word."""

import os
import wave
import time
import struct
from pathlib import Path

DATA_DIR = Path(os.path.expanduser("~/.local/share/companion-ai/wake-training-data"))
MODEL_DIR = Path(os.path.expanduser("~/.local/share/companion-ai/wake-models"))


def record_examples(audio_capture, label: str = "positive",
                    num_examples: int = 30, duration: float = 2.0):
    """Record wake word examples interactively."""
    out_dir = DATA_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Recording {num_examples} {label} examples ===")
    print(f"Each recording lasts {duration}s.")
    if label == "positive":
        print("Say 'Lina' or 'Hey, Lina' after the beep.")
    else:
        print("Stay silent or make non-wake-word sounds.")

    audio_capture.open()
    try:
        for i in range(num_examples):
            input(f"\n  Press Enter for example {i+1}/{num_examples}...")
            frames = []
            num_frames = int(audio_capture.sample_rate * duration / audio_capture.frame_size)
            for _ in range(num_frames):
                frames.append(audio_capture.read_frame())

            filename = out_dir / f"{label}_{int(time.time())}_{i:03d}.wav"
            _save_wav(filename, b"".join(frames), audio_capture.sample_rate)
            print(f"  Saved: {filename.name}")
    finally:
        audio_capture.close()

    print(f"\nDone! Recorded {num_examples} {label} examples in {out_dir}")


def _save_wav(path: Path, raw_audio: bytes, sample_rate: int):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw_audio)


def train_model(target_phrase: str = "lina"):
    """Train a wake word model using openWakeWord's training pipeline.

    This generates synthetic examples + augments with recorded ones,
    then exports an ONNX model.
    """
    try:
        from openwakeword.train import train_custom_model
    except ImportError:
        print("ERROR: openwakeword training utilities not available.")
        print("You may need to clone the openWakeWord repo and run training manually.")
        print("See: https://github.com/dscripka/openWakeWord/blob/main/notebooks/automatic_model_training.ipynb")
        _print_manual_instructions(target_phrase)
        return None

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output_path = MODEL_DIR / f"{target_phrase}.onnx"

    config = {
        "target_phrase": target_phrase,
        "model_name": target_phrase,
        "n_samples": 5000,
        "n_samples_val": 1000,
        "augmentation_rounds": 1000,
        "target_false_positives_per_hour": 0.2,
        "output_dir": str(MODEL_DIR),
    }

    positive_dir = DATA_DIR / "positive"
    if positive_dir.exists() and any(positive_dir.iterdir()):
        config["custom_positive_data"] = str(positive_dir)
        print(f"Including {len(list(positive_dir.glob('*.wav')))} custom positive samples")

    negative_dir = DATA_DIR / "negative"
    if negative_dir.exists() and any(negative_dir.iterdir()):
        config["custom_negative_data"] = str(negative_dir)

    print(f"Training wake word model for '{target_phrase}'...")
    print(f"Output will be saved to: {output_path}")

    try:
        train_custom_model(config)
        print(f"\nModel trained successfully: {output_path}")
        return str(output_path)
    except Exception as e:
        print(f"Training failed: {e}")
        _print_manual_instructions(target_phrase)
        return None


def _print_manual_instructions(target_phrase: str):
    print(f"""
=== Manual Training Instructions ===
1. Clone openWakeWord:
   git clone https://github.com/dscripka/openWakeWord.git /tmp/openwakeword

2. Use the training notebook or script:
   cd /tmp/openwakeword
   python openwakeword/train.py --training_config <your_config.yaml> --generate_clips
   python openwakeword/train.py --training_config <your_config.yaml> --augment_clips
   python openwakeword/train.py --training_config <your_config.yaml> --train_model

3. Copy the resulting .onnx model to:
   {MODEL_DIR}/{target_phrase}.onnx

Your recorded examples are in: {DATA_DIR}
""")
