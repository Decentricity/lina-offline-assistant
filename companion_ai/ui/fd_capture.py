"""Capture OS-level stderr (fd 2) from C libraries like ALSA/JACK."""

from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager
from typing import Callable, Iterator


class FD2Capture:
    """Redirect file descriptor 2 to a pipe and forward lines to a callback."""

    def __init__(self, on_line: Callable[[str], None]):
        self.on_line = on_line
        self._read_fd, write_fd = os.pipe()
        self._saved_stderr_fd = os.dup(2)
        os.dup2(write_fd, 2)
        os.close(write_fd)
        sys.stderr = os.fdopen(2, "w", encoding="utf-8", errors="replace", closefd=False)
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        with os.fdopen(self._read_fd, "rb", closefd=True) as reader:
            buf = b""
            while self._running:
                try:
                    chunk = reader.read(4096)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        text = line.decode("utf-8", errors="replace").strip()
                        if text:
                            self.on_line(text)
                except OSError:
                    break
            tail = buf.decode("utf-8", errors="replace").strip()
            if tail:
                self.on_line(tail)

    def restore(self) -> None:
        self._running = False
        try:
            os.dup2(self._saved_stderr_fd, 2)
            os.close(self._saved_stderr_fd)
        except OSError:
            pass
        sys.stderr = sys.__stderr__


@contextmanager
def capture_stderr_to(on_line: Callable[[str], None]) -> Iterator[None]:
    """Context manager: route fd 2 lines to callback, then restore."""
    capture = FD2Capture(on_line)
    try:
        yield
    finally:
        capture.restore()
