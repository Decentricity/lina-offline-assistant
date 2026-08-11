"""Play random adaptive 'thinking filler' sounds while Lina computes."""

from __future__ import annotations

import os
import random
import threading
from pathlib import Path

from .audio_playback import playback_lock, play_wav, stop_process


THINKING_DIR = Path(os.path.expanduser("~/.local/share/companion-ai/thinking-sounds"))


class ThinkingFiller:
    """Background player for um/hmm fillers during the thinking phase.

    Plays a random sequence of short clips and stops immediately when the
    thinking context exits (adaptive to whatever the real latency is).
    """

    def __init__(self, sounds_dir: Path | None = None):
        self.sounds_dir = sounds_dir or THINKING_DIR
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc = None
        self._proc_lock = threading.Lock()

    def __enter__(self):
        sounds = sorted(self.sounds_dir.glob("think_*.wav"))
        if not sounds:
            return self
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._play_sequence, args=(sounds,), daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop.set()
        self._kill_player(settle=True)
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
        return False

    def _kill_player(self, settle: bool = False):
        with self._proc_lock:
            proc = self._proc
            self._proc = None
        stop_process(proc, settle_s=0.2 if settle else 0.05)

    def _play_sequence(self, sounds: list[Path]):
        playlist = sounds[:]
        random.shuffle(playlist)
        i = 0
        while not self._stop.is_set():
            if i >= len(playlist):
                random.shuffle(playlist)
                i = 0
            path = playlist[i]
            i += 1

            # Re-check after selecting path to avoid race with __exit__.
            if self._stop.is_set():
                return

            proc = None
            try:
                with playback_lock():
                    if self._stop.is_set():
                        return
                    with self._proc_lock:
                        self._proc = play_wav(path)
                        proc = self._proc
                    if proc is None:
                        return
                    # Hold the lock for the whole clip so TTS cannot overlap.
                    while proc.poll() is None:
                        if self._stop.wait(0.05):
                            stop_process(proc, settle_s=0.05)
                            with self._proc_lock:
                                if self._proc is proc:
                                    self._proc = None
                            return
            except Exception:
                return
            finally:
                with self._proc_lock:
                    if proc is not None and self._proc is proc:
                        self._proc = None

            # Natural pause between thinking noises (3.0–6.0s).
            gap = random.uniform(3.0, 6.0)
            if self._stop.wait(gap):
                return
