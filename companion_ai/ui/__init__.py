"""Pluggable UI backends for plain CLI vs panel TUI."""

from __future__ import annotations

import queue
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Callable


class MessageKind(Enum):
    USER = "user"
    LINA = "lina"
    SYSTEM = "system"
    MEMORY = "memory"
    THINKING = "thinking"
    THINKING_STOP = "thinking_stop"


@dataclass
class UIMessage:
    kind: MessageKind
    text: str = ""


class UIBackend(ABC):
    @abstractmethod
    def post(self, kind: MessageKind, text: str = "") -> None: ...

    def say_user(self, text: str) -> None:
        self.post(MessageKind.USER, text)

    def say_lina(self, text: str) -> None:
        self.post(MessageKind.LINA, text)

    def say_system(self, text: str) -> None:
        self.post(MessageKind.SYSTEM, text)

    def say_memory(self, text: str) -> None:
        self.post(MessageKind.MEMORY, text)


class PlainBackend(UIBackend):
    """Fallback single-stream console output."""

    WHITE = "\033[97m"
    PINK = "\033[95m"
    DARK_BLUE = "\033[34m"
    RESET = "\033[0m"
    _SPINNER = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

    def __init__(self):
        self._thinking_stop: threading.Event | None = None
        self._thinking_thread: threading.Thread | None = None

    def post(self, kind: MessageKind, text: str = "") -> None:
        if kind == MessageKind.USER:
            print(f"{self.WHITE}[User] {text}{self.RESET}")
        elif kind == MessageKind.LINA:
            print(f"{self.WHITE}[Lina] {text}{self.RESET}")
        elif kind == MessageKind.SYSTEM:
            print(f"{self.DARK_BLUE}{text}{self.RESET}")
        elif kind == MessageKind.MEMORY:
            print(f"{self.PINK}[Memory] {text}{self.RESET}")
        elif kind == MessageKind.THINKING:
            self._start_thinking(text or "thinking")
        elif kind == MessageKind.THINKING_STOP:
            self._stop_thinking()

    def _start_thinking(self, label: str) -> None:
        self._stop_thinking()
        self._thinking_stop = threading.Event()

        def spin():
            i = 0
            while self._thinking_stop and not self._thinking_stop.is_set():
                frame = self._SPINNER[i % len(self._SPINNER)]
                sys.stdout.write(f"\r{self.DARK_BLUE}{frame} {label}...{self.RESET}")
                sys.stdout.flush()
                i += 1
                time.sleep(0.08)

        self._thinking_thread = threading.Thread(target=spin, daemon=True)
        self._thinking_thread.start()

    def _stop_thinking(self) -> None:
        if self._thinking_stop:
            self._thinking_stop.set()
        if self._thinking_thread:
            self._thinking_thread.join(timeout=1.0)
        self._thinking_stop = None
        self._thinking_thread = None
        sys.stdout.write("\r\033[K")
        sys.stdout.flush()


class QueueBackend(UIBackend):
    """Thread-safe queue for the Textual TUI to drain."""

    def __init__(self):
        self.queue: queue.Queue[UIMessage] = queue.Queue()

    def post(self, kind: MessageKind, text: str = "") -> None:
        self.queue.put(UIMessage(kind=kind, text=text))


_ui: UIBackend = PlainBackend()


def set_ui(backend: UIBackend) -> None:
    global _ui
    _ui = backend


def get_ui() -> UIBackend:
    return _ui


def say_user(text: str) -> None:
    get_ui().say_user(text)


def say_lina(text: str) -> None:
    get_ui().say_lina(text)


def say_system(text: str) -> None:
    get_ui().say_system(text)


def say_memory(text: str) -> None:
    get_ui().say_memory(text)


class ThinkingSpinner:
    def __init__(self, label: str = "thinking"):
        self._label = label

    def __enter__(self):
        get_ui().post(MessageKind.THINKING, self._label)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        get_ui().post(MessageKind.THINKING_STOP)
        return False


class SystemStderr:
    """Capture ALSA/JACK/etc. stderr into the system panel."""

    def __init__(self, fallback=None):
        self._fallback = fallback or sys.__stderr__

    def write(self, data: str) -> int:
        if not data:
            return 0
        for line in data.splitlines():
            stripped = line.strip()
            if stripped:
                get_ui().say_system(stripped)
        return len(data)

    def flush(self) -> None:
        if hasattr(self._fallback, "flush"):
            self._fallback.flush()

    def fileno(self) -> int:
        return self._fallback.fileno()
