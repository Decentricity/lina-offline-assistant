#!/usr/bin/env python3
"""
Retrain wake word with more examples + augmentation for robustness.

Records 60 positive examples with guidance on varying your delivery,
then augments them 5x (pitch, volume, noise) for 300+ effective training samples.
"""

import os
import sys
import wave
import time
import pickle
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/decentricity/companion-ai")

from companion_ai.audio_capture import AudioCapture

DATA_DIR = Path(os.path.expanduser("~/.local/share/companion-ai/wake-training-data"))
MODEL_DIR = Path(os.path.expanduser("~/.local/share/companion-ai/wake-models"))
POSITIVE_DIR = DATA_DIR / "positive"
NEGATIVE_DIR = DATA_DIR / "negative"


def save_wav(path: Path, audio: np.ndarray, sample_rate: int = 16000):
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.astype(np.int16).tobytes())


def augment_audio(audio: np.ndarray, sr: int = 16000) -> list[np.ndarray]:
    """Generate augmented versions: pitch shift, volume, noise."""
    augmented = []
    audio_f = audio.astype(np.float32)

    # Volume variations
    for gain in [0.5, 0.7, 1.3, 1.5]:
        aug = np.clip(audio_f * gain, -32768, 32767).astype(np.int16)
        augmented.append(aug)

    # Add noise
    for snr_db in [20, 15, 10]:
        noise = np.random.randn(len(audio_f)) * (np.std(audio_f) / (10 ** (snr_db / 20)))
        aug = np.clip(audio_f + noise, -32768, 32767).astype(np.int16)
        augmented.append(aug)

    # Time shift (shift by up to 0.2s in either direction)
    for shift in [-3200, -1600, 1600, 3200]:
        if shift > 0:
            aug = np.concatenate([np.zeros(shift, dtype=np.int16), audio[:len(audio)-shift]])
        else:
            aug = np.concatenate([audio[-shift:], np.zeros(-shift, dtype=np.int16)])
        augmented.append(aug)

    return augmented


def record_phase():
    """Record positive and negative examples with guidance."""
    cap = AudioCapture(device_name="plughw:CARD=Mini,DEV=0", sample_rate=16000)

    print("=" * 50)
    print("  WAKE WORD RETRAINING — Recording Phase")
    print("=" * 50)
    print()
    print("We'll record 60 positive and 30 negative examples.")
    print()
    print("TIPS for better results:")
    print("  - Vary your distance from the mic (close, arm's length)")
    print("  - Vary your tone (normal, quiet, slightly louder)")
    print("  - Vary your speed (normal, slightly faster, slightly slower)")
    print("  - Each recording is ONE phrase — the prompts tell you which one")
    print()
    input("Press Enter when ready to start recording positives...")

    # Record positives in batches with prompts
    POSITIVE_DIR.mkdir(parents=True, exist_ok=True)
    cap.open()

    prompts = [
        ("Normal voice, say 'Lina' (just the word, once per recording)", 20),
        ("Normal voice, say 'Hey, Lina' (once per recording)", 20),
        ("Quieter or farther from mic, alternate between 'Lina' and 'Hey, Lina'", 20),
    ]

    total_recorded = 0
    for instruction, count in prompts:
        print(f"\n--- {instruction} ({count} examples) ---")
        for i in range(count):
            input(f"  [{total_recorded+1}/60] Press Enter, then speak...")
            frames = []
            num_frames = int(16000 * 2.5 / 480)  # 2.5 seconds
            for _ in range(num_frames):
                frames.append(cap.read_frame())
            raw = b"".join(frames)
            audio = np.frombuffer(raw, dtype=np.int16)
            filename = POSITIVE_DIR / f"positive_{int(time.time())}_{total_recorded:03d}.wav"
            save_wav(filename, audio)
            total_recorded += 1

    print(f"\nRecorded {total_recorded} positive examples.")

    # Record negatives
    print("\n--- Now recording 30 NEGATIVE examples ---")
    print("Say random words (NOT Lina), cough, tap desk, stay silent, etc.")
    NEGATIVE_DIR.mkdir(parents=True, exist_ok=True)

    for i in range(30):
        input(f"  [{i+1}/30] Press Enter, then make non-wake-word sounds...")
        frames = []
        num_frames = int(16000 * 2.5 / 480)
        for _ in range(num_frames):
            frames.append(cap.read_frame())
        raw = b"".join(frames)
        audio = np.frombuffer(raw, dtype=np.int16)
        filename = NEGATIVE_DIR / f"negative_{int(time.time())}_{i:03d}.wav"
        save_wav(filename, audio)

    cap.close()
    print("\nRecording complete!")


def train_phase():
    """Train with augmentation."""
    from openwakeword.utils import AudioFeatures
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    print("\n" + "=" * 50)
    print("  TRAINING PHASE")
    print("=" * 50)

    fe = AudioFeatures()

    positive_files = sorted(POSITIVE_DIR.glob("*.wav"))
    negative_files = sorted(NEGATIVE_DIR.glob("*.wav"))
    print(f"\nRaw samples: {len(positive_files)} positive, {len(negative_files)} negative")

    # Load and augment positives
    print("Augmenting positive samples (5x)...")
    pos_clips = []
    for f in positive_files:
        with wave.open(str(f), "rb") as wf:
            audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        pos_clips.append(audio)
        pos_clips.extend(augment_audio(audio))

    # Load negatives (augment less — 2x)
    print("Augmenting negative samples (2x)...")
    neg_clips = []
    for f in negative_files:
        with wave.open(str(f), "rb") as wf:
            audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        neg_clips.append(audio)
        # Just volume + noise augmentation for negatives
        audio_f = audio.astype(np.float32)
        for gain in [0.7, 1.3]:
            neg_clips.append(np.clip(audio_f * gain, -32768, 32767).astype(np.int16))

    print(f"Effective training set: {len(pos_clips)} positive, {len(neg_clips)} negative")

    # Extract embeddings
    clip_length = 32000
    print("\nExtracting embeddings (this may take a minute)...")

    def get_embedding(audio):
        if len(audio) < clip_length:
            audio = np.pad(audio, (0, clip_length - len(audio)))
        else:
            audio = audio[:clip_length]
        clip = audio.reshape(1, -1)
        return fe.embed_clips(clip).flatten()

    pos_emb = [get_embedding(c) for c in pos_clips]
    neg_emb = [get_embedding(c) for c in neg_clips]

    X = np.vstack(pos_emb + neg_emb)
    y = np.array([1] * len(pos_emb) + [0] * len(neg_emb))

    print(f"\nTraining on {len(X)} samples, {X.shape[1]} features...")
    clf = LogisticRegression(max_iter=5000, C=0.5, class_weight='balanced')

    n_splits = min(5, min(len(pos_emb), len(neg_emb)))
    scores = cross_val_score(clf, X, y, cv=n_splits, scoring='accuracy')
    print(f"Cross-validation accuracy: {scores.mean():.1%} (+/- {scores.std():.1%})")

    clf.fit(X, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output_path = MODEL_DIR / "lina.pkl"
    with open(output_path, "wb") as f:
        pickle.dump({"model": clf, "type": "oww_embedding"}, f)

    print(f"\nModel saved to: {output_path}")
    print("Done! Test with:  python3 scripts/test_wakeword_live.py")


if __name__ == "__main__":
    record_phase()
    train_phase()
