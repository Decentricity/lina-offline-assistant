#!/usr/bin/env python3
"""
Train a custom 'lina' wake word model using recorded examples.

Uses openWakeWord's feature extraction pipeline with correct input shapes,
then trains a small classifier on the extracted embeddings.

Usage:
    python3 scripts/train_wakeword_model.py
"""

import os
import sys
import wave
import pickle
from pathlib import Path

import numpy as np

DATA_DIR = Path(os.path.expanduser("~/.local/share/companion-ai/wake-training-data"))
MODEL_DIR = Path(os.path.expanduser("~/.local/share/companion-ai/wake-models"))

POSITIVE_DIR = DATA_DIR / "positive"
NEGATIVE_DIR = DATA_DIR / "negative"


def load_wav(wav_path: Path) -> np.ndarray:
    """Load wav as int16 mono 16kHz."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        return np.frombuffer(frames, dtype=np.int16)


def extract_embeddings(audio_files: list[Path]) -> np.ndarray:
    """Extract openWakeWord embeddings from a list of audio files."""
    from openwakeword.utils import AudioFeatures

    feature_extractor = AudioFeatures()
    embeddings = []

    for f in audio_files:
        audio = load_wav(f)
        # Pad/trim to 2s
        target_len = 32000
        if len(audio) < target_len:
            audio = np.pad(audio, (0, target_len - len(audio)))
        else:
            audio = audio[:target_len]

        # embed_clips expects shape (n_clips, n_samples)
        clip = audio.reshape(1, -1)
        embedding = feature_extractor.embed_clips(clip)
        if embedding is not None and len(embedding) > 0:
            embeddings.append(embedding.flatten())

    return np.vstack(embeddings) if embeddings else np.array([])


def train():
    print("\n=== Training Wake Word Model for 'Lina' ===\n")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    positive_files = sorted(POSITIVE_DIR.glob("*.wav"))
    negative_files = sorted(NEGATIVE_DIR.glob("*.wav"))

    print(f"Positive samples: {len(positive_files)}")
    print(f"Negative samples: {len(negative_files)}")

    if len(positive_files) < 5:
        print("ERROR: Need at least 5 positive samples.")
        sys.exit(1)

    print("\nExtracting embeddings from positive samples...")
    pos_embeddings = extract_embeddings(positive_files)
    print(f"  Got {len(pos_embeddings)} positive embeddings")

    print("Extracting embeddings from negative samples...")
    neg_embeddings = extract_embeddings(negative_files)
    print(f"  Got {len(neg_embeddings)} negative embeddings")

    if len(pos_embeddings) == 0 or len(neg_embeddings) == 0:
        print("\nOpenWakeWord embedding extraction failed. Using spectral fallback...")
        train_spectral_fallback(positive_files, negative_files)
        return

    X = np.vstack([pos_embeddings, neg_embeddings])
    y = np.array([1] * len(pos_embeddings) + [0] * len(neg_embeddings))

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score

    print(f"\nTraining classifier: {X.shape[0]} samples, {X.shape[1]} features")
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced')

    n_splits = min(5, min(len(pos_embeddings), len(neg_embeddings)))
    if n_splits >= 2:
        scores = cross_val_score(clf, X, y, cv=n_splits, scoring='accuracy')
        print(f"Cross-validation accuracy: {scores.mean():.1%} (+/- {scores.std():.1%})")

    clf.fit(X, y)

    output_path = MODEL_DIR / "lina.pkl"
    with open(output_path, "wb") as f:
        pickle.dump({"model": clf, "type": "oww_embedding"}, f)

    print(f"\nModel saved to: {output_path}")
    print("Wake word detector ready!")


def train_spectral_fallback(positive_files, negative_files):
    """Fallback using simple spectral features."""
    from sklearn.linear_model import LogisticRegression

    features = []
    labels = []

    for f in positive_files:
        audio = load_wav(f).astype(np.float32) / 32768.0
        features.append(spectral_features(audio))
        labels.append(1)

    for f in negative_files:
        audio = load_wav(f).astype(np.float32) / 32768.0
        features.append(spectral_features(audio))
        labels.append(0)

    X = np.vstack(features)
    y = np.array(labels)

    clf = LogisticRegression(max_iter=2000, class_weight='balanced')
    clf.fit(X, y)

    from sklearn.model_selection import cross_val_score
    scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy')
    print(f"Cross-validation accuracy: {scores.mean():.1%} (+/- {scores.std():.1%})")

    clf.fit(X, y)
    output_path = MODEL_DIR / "lina.pkl"
    with open(output_path, "wb") as f:
        pickle.dump({"model": clf, "type": "spectral"}, f)

    print(f"\nModel saved to: {output_path}")
    print("Wake word detector ready (spectral fallback)!")


def spectral_features(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Extract MFCC-like spectral features."""
    # Pad/trim to 2s
    target = sr * 2
    if len(audio) < target:
        audio = np.pad(audio, (0, target - len(audio)))
    else:
        audio = audio[:target]

    # Compute spectrogram in 64 windows
    n_windows = 64
    win_size = len(audio) // n_windows
    features = []
    for i in range(n_windows):
        window = audio[i * win_size:(i + 1) * win_size]
        fft = np.abs(np.fft.rfft(window * np.hanning(len(window))))
        # Bin into 16 frequency bands
        n_bins = 16
        bin_size = max(1, len(fft) // n_bins)
        bands = [np.mean(fft[j*bin_size:(j+1)*bin_size]) for j in range(n_bins)]
        features.extend(bands)

    # Add global stats
    energy = np.sum(audio ** 2) / len(audio)
    zcr = np.sum(np.abs(np.diff(np.sign(audio)))) / (2 * len(audio))
    features.extend([energy, zcr])

    return np.array(features)


if __name__ == "__main__":
    train()
