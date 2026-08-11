"""Shared ALSA playback helpers.

Only one aplay/Piper playback should touch the speakers at a time.
Killing aplay mid-stream without settling the device causes loud static pops.
"""

from __future__ import annotations

import subprocess
import threading
import time
import wave
from pathlib import Path
import tempfile


_PLAYBACK_LOCK = threading.RLock()


def playback_lock() -> threading.RLock:
    return _PLAYBACK_LOCK


def play_wav(path: str | Path, check: bool = False) -> subprocess.Popen:
    """Start aplay for a WAV. Caller must hold playback_lock if exclusive."""
    return subprocess.Popen(
        ["aplay", "-q", str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def stop_process(proc: subprocess.Popen | None, settle_s: float = 0.15) -> None:
    """Stop an aplay process and give ALSA a moment to drain/settle."""
    if proc is None:
        return
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=0.8)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=0.5)
            except Exception:
                pass
    # Brief settle so the next playback doesn't start on a dirty device buffer.
    time.sleep(settle_s)


def play_silence(duration_s: float = 0.05, sample_rate: int = 22050) -> None:
    """Play a short silence clip to clear residual ALSA state (best-effort)."""
    n = max(1, int(sample_rate * duration_s))
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name
    try:
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(b"\x00\x00" * n)
        with _PLAYBACK_LOCK:
            proc = play_wav(path)
            try:
                proc.wait(timeout=2.0)
            except Exception:
                stop_process(proc, settle_s=0.05)
    finally:
        Path(path).unlink(missing_ok=True)
