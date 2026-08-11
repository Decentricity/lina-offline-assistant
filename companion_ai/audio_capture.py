"""Audio capture from ALSA device using PyAudio."""

from contextlib import nullcontext

import numpy as np
import pyaudio
from typing import Generator

from .ui import get_ui
from .ui.fd_capture import capture_stderr_to


class AudioCapture:
    def __init__(self, device_name: str = "plughw:CARD=Mini,DEV=0",
                 sample_rate: int = 16000, frame_duration_ms: int = 30):
        self.device_name = device_name
        self.sample_rate = sample_rate
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        self._pa = None
        self._stream = None

    def _find_device_index(self, pa: pyaudio.PyAudio) -> int:
        for i in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(i)
            if info["maxInputChannels"] > 0 and "Mini" in info.get("name", ""):
                return i
        raise RuntimeError(
            f"Could not find input device matching 'Mini'. "
            f"Check that Razer Seiren Mini is connected."
        )

    def open(self):
        ui = get_ui()
        ctx = capture_stderr_to(ui.say_system) if ui else nullcontext()

        with ctx:
            self._pa = pyaudio.PyAudio()
            device_index = self._find_device_index(self._pa)
            self._stream = self._pa.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=self.sample_rate,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=self.frame_size,
            )

    def close(self):
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        if self._pa:
            self._pa.terminate()
        self._stream = None
        self._pa = None

    def read_frame(self) -> bytes:
        return self._stream.read(self.frame_size, exception_on_overflow=False)

    def stream_frames(self) -> Generator[bytes, None, None]:
        while True:
            yield self.read_frame()

    def read_frame_np(self) -> np.ndarray:
        raw = self.read_frame()
        return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    def test(self, duration_seconds: float = 3.0) -> np.ndarray:
        """Record a short clip and return as numpy array for testing."""
        self.open()
        frames = []
        num_frames = int(self.sample_rate * duration_seconds / self.frame_size)
        for _ in range(num_frames):
            frames.append(self.read_frame())
        self.close()
        raw = b"".join(frames)
        return np.frombuffer(raw, dtype=np.int16)
