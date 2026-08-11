"""btop-style multi-panel TUI for Lina."""

from __future__ import annotations

import threading

from rich.markup import escape
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.widgets import Footer, Header, RichLog, Static

from companion_ai.agent import CompanionAgent
from companion_ai.ui import MessageKind, QueueBackend, set_ui


DISCUSSION_STYLE = "white"
SYSTEM_STYLE = "#3366cc"
MEMORY_STYLE = "#ff79c6"


class LinaApp(App):
    """Three-panel companion interface: discussion, system, memory."""

    CSS = """
    Screen {
        layout: vertical;
        background: #0d1117;
    }

    #discussion-panel {
        height: 2fr;
        border: round #3d4451;
        margin: 0 1;
    }

    #bottom-row {
        height: 1fr;
        margin: 0 1 1 1;
    }

    #system-panel {
        width: 1fr;
        border: round #3366cc;
        margin-right: 1;
    }

    #memory-panel {
        width: 1fr;
        border: round #ff79c6;
    }

    .panel-title {
        height: 1;
        padding: 0 1;
        background: #161b22;
        color: #8b949e;
        text-style: bold;
    }

    RichLog {
        background: #0d1117;
        padding: 0 1;
    }

    #discussion-log {
        height: 1fr;
    }

    #system-log {
        height: 1fr;
    }

    #memory-log {
        height: 1fr;
    }

    Footer {
        background: #161b22;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("ctrl+c", "quit", "Quit"),
    ]

    def __init__(self, agent: CompanionAgent, ui_backend: QueueBackend):
        super().__init__()
        self.agent = agent
        self.ui_backend = ui_backend
        self._agent_thread: threading.Thread | None = None
        self._thinking_frames = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
        self._thinking_index = 0
        self._thinking_active = False
        self._thinking_label = "thinking"

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)

        with Vertical(id="discussion-panel"):
            yield Static("Discussion", classes="panel-title")
            yield RichLog(id="discussion-log", wrap=True, markup=True, auto_scroll=True)

        with Horizontal(id="bottom-row"):
            with Vertical(id="system-panel"):
                yield Static("System", classes="panel-title")
                yield RichLog(id="system-log", wrap=True, markup=True, auto_scroll=True)
            with Vertical(id="memory-panel"):
                yield Static("Memory", classes="panel-title")
                yield RichLog(id="memory-log", wrap=True, markup=True, auto_scroll=True)

        yield Footer()

    def on_mount(self) -> None:
        set_ui(self.ui_backend)
        self.sub_title = "listening"
        self.ui_backend.say_system("[Lina] Interface ready.")

        self.set_interval(0.05, self._drain_ui_queue)
        self.set_interval(0.08, self._animate_thinking)

        self._agent_thread = threading.Thread(target=self._run_agent, daemon=True)
        self._agent_thread.start()

    def _run_agent(self) -> None:
        try:
            self.agent.run()
        except Exception as exc:
            self.ui_backend.say_system(f"Agent error: {exc}")

    def _drain_ui_queue(self) -> None:
        discussion = self.query_one("#discussion-log", RichLog)
        system = self.query_one("#system-log", RichLog)
        memory = self.query_one("#memory-log", RichLog)

        while True:
            try:
                msg = self.ui_backend.queue.get_nowait()
            except Exception:
                break

            safe = escape(msg.text)
            if msg.kind == MessageKind.USER:
                discussion.write(f"[{DISCUSSION_STYLE}][User] {safe}[/]")
            elif msg.kind == MessageKind.LINA:
                discussion.write(f"[{DISCUSSION_STYLE}][Lina] {safe}[/]")
            elif msg.kind == MessageKind.SYSTEM:
                system.write(f"[{SYSTEM_STYLE}]{safe}[/]")
            elif msg.kind == MessageKind.MEMORY:
                memory.write(f"[{MEMORY_STYLE}]{safe}[/]")
            elif msg.kind == MessageKind.THINKING:
                self._thinking_active = True
                self._thinking_label = msg.text or "thinking"
            elif msg.kind == MessageKind.THINKING_STOP:
                self._thinking_active = False

    def _animate_thinking(self) -> None:
        if self._thinking_active:
            self._thinking_index = (self._thinking_index + 1) % len(self._thinking_frames)
            frame = self._thinking_frames[self._thinking_index]
            self.sub_title = f"{frame} {self._thinking_label}..."
        elif self.sub_title != "listening":
            self.sub_title = "listening"

    def action_quit(self) -> None:
        self.agent.stop()
        self.exit()


def run_tui(agent: CompanionAgent) -> None:
    backend = QueueBackend()
    LinaApp(agent, backend).run()
