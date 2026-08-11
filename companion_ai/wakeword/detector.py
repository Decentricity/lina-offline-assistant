"""Wake word detection using trained sklearn model + openWakeWord embeddings."""

import os
import time
import pickle
from pathlib import Path

import numpy as np

try:
    from openwakeword.utils import AudioFeatures
except ImportError:
    AudioFeatures = None


class WakeWordDetector:
    def __init__(self, model_path: str, threshold: float = 0.7,
                 cooldown_seconds: float = 2.0):
        if AudioFeatures is None:
            raise ImportError("openwakeword is not installed")
        self.model_path = os.path.expanduser(model_path)
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self._last_trigger = 0.0
        self._model = None
        self._feature_extractor = None
        self._buffer: list[np.ndarray] = []
        self._buffer_samples = 0
        self._clip_length = 32000  # 2 seconds at 16kHz

    def load(self):
        pkl_path = self.model_path.replace(".onnx", ".pkl")
        if os.path.exists(pkl_path):
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
            self._model = data["model"]
        else:
            raise FileNotFoundError(
                f"No wake word model found at {pkl_path}. "
                f"Run: python3 scripts/train_wakeword_model.py"
            )
        self._feature_extractor = AudioFeatures()

    def process_frame(self, audio_frame: np.ndarray) -> bool:
        """Process a single audio frame (16kHz int16 or float32 mono).
        Returns True if wake word detected and cooldown elapsed.

        Accumulates frames into a 2-second sliding window, then classifies.
        """
        if self._model is None:
            self.load()

        # Convert float32 to int16 if needed
        if audio_frame.dtype == np.float32:
            frame_int16 = (audio_frame * 32768).astype(np.int16)
        else:
            frame_int16 = audio_frame

        self._buffer.append(frame_int16)
        self._buffer_samples += len(frame_int16)

        # Only classify when we have ~1.5 seconds of audio (allow shorter clips)
        min_samples = int(self._clip_length * 0.75)
        if self._buffer_samples < min_samples:
            return False

        # Combine buffer and pad to clip_length if needed
        combined = np.concatenate(self._buffer)[-self._clip_length:]
        if len(combined) < self._clip_length:
            combined = np.pad(combined, (0, self._clip_length - len(combined)))
        self._buffer = [combined[-self._clip_length // 2:]]  # keep last 1s for overlap
        self._buffer_samples = len(self._buffer[0])

        # Extract embedding
        clip = combined.reshape(1, -1)
        embedding = self._feature_extractor.embed_clips(clip)

        if embedding is None or len(embedding) == 0:
            return False

        # Classify
        features = embedding.flatten().reshape(1, -1)
        prob = self._model.predict_proba(features)[0][1]

        if prob >= self.threshold:
            now = time.time()
            if now - self._last_trigger >= self.cooldown_seconds:
                self._last_trigger = now
                self._buffer = []
                self._buffer_samples = 0
                return True

        return False
