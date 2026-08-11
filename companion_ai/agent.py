"""Companion AI orchestrator: ties together all components."""

import os
import time
import threading
import httpx
from pathlib import Path

from .audio_capture import AudioCapture
from .wakeword.detector import WakeWordDetector
from .stt.whisper_engine import WhisperSTT, VADRecorder
from .memory.vector_store import MemoryStore
from .memory.memory_extractor import MemoryExtractor
from .tts_engine import PiperTTS
from .thinking_filler import ThinkingFiller
from .ui import ThinkingSpinner, say_lina, say_memory, say_system, say_user


PROMPTS_DIR = Path(__file__).parent / "prompts"


class CompanionAgent:
    def __init__(self, config: dict):
        audio_cfg = config["audio"]
        wake_cfg = config["wakeword"]
        stt_cfg = config["stt"]
        llm_cfg = config["llm"]
        mem_cfg = config["memory"]
        tts_cfg = config["tts"]

        self.audio = AudioCapture(
            device_name=audio_cfg["device"],
            sample_rate=audio_cfg["sample_rate"],
            frame_duration_ms=audio_cfg["frame_duration_ms"],
        )

        model_path = os.path.expanduser(wake_cfg["model_path"])
        self.wakeword = WakeWordDetector(
            model_path=model_path,
            threshold=wake_cfg["threshold"],
            cooldown_seconds=wake_cfg["cooldown_seconds"],
        )

        self.stt = WhisperSTT(
            model_size=stt_cfg["model_size"],
            device=stt_cfg["device"],
            compute_type=stt_cfg["compute_type"],
        )

        self.vad = VADRecorder(
            sample_rate=audio_cfg["sample_rate"],
            frame_duration_ms=audio_cfg["frame_duration_ms"],
        )

        self.memory = MemoryStore(
            db_path=mem_cfg["db_path"],
            embedding_model=llm_cfg["embedding_model"],
            ollama_url=llm_cfg["ollama_url"],
        )

        self.extractor = MemoryExtractor(
            model=llm_cfg["model"],
            ollama_url=llm_cfg["ollama_url"],
        )

        self.tts = PiperTTS(
            voice=tts_cfg["voice"],
            speaking_rate=tts_cfg["speaking_rate"],
            volume=tts_cfg["volume"],
        )

        self.ollama_url = llm_cfg["ollama_url"]
        self.llm_model = llm_cfg["model"]
        self.rolling_window = llm_cfg["rolling_window"]
        self.top_k = mem_cfg["top_k"]

        self._conversation_history: list[dict] = []
        self._system_prompt = (PROMPTS_DIR / "companion_system_prompt.txt").read_text()
        self._running = False
        self._resume_listening_at: float = 0.0

    def run(self):
        """Main loop: continuously listen for speech, then converse."""
        say_system("[Lina] Starting companion AI...")
        say_system(f"[Lina] Listening continuously on {self.audio.device_name}")

        self.stt.load()
        self.audio.open()
        self._running = True

        # Pre-roll so we don't miss the first syllables after VAD triggers.
        pre_roll_frames: list[bytes] = []
        pre_roll_max = 10  # 10 * 30ms ~ 300ms

        try:
            while self._running:
                raw = self.audio.read_frame()

                # During TTS, we want to ignore mic frames to avoid self-hearing.
                if time.time() < self._resume_listening_at:
                    continue

                pre_roll_frames.append(raw)
                if len(pre_roll_frames) > pre_roll_max:
                    pre_roll_frames = pre_roll_frames[-pre_roll_max:]

                if self.vad.is_speech_frame(raw):
                    self._handle_interaction(initial_raw_frames=pre_roll_frames)
                    pre_roll_frames = []
        except KeyboardInterrupt:
            say_system("[Lina] Shutting down...")
        finally:
            self.audio.close()
            self._running = False

    def _handle_interaction(self, initial_raw_frames: list[bytes]):
        """Handle one spoken utterance."""
        audio = self.vad.record_until_silence(
            self.audio, initial_raw_frames=initial_raw_frames
        )
        user_text = self.stt.transcribe(audio)

        if not user_text.strip():
            say_system("[Lina] (no speech detected)")
            return

        say_user(user_text)

        with ThinkingSpinner("thinking"), ThinkingFiller():
            relevant_memories = self.memory.query(user_text, top_k=self.top_k)
            reply = self._chat(user_text, relevant_memories)

        # ThinkingFiller.__exit__ already stops aplay + settles ALSA.
        # Extra beat before reply playback avoids residual device glitches.
        time.sleep(0.12)

        say_lina(reply)

        # Prevent self-hearing: ignore mic frames while speaking + short tail.
        self._resume_listening_at = time.time() + 0.15
        self.tts.speak(reply)
        self._resume_listening_at = time.time() + 0.5

        # Store memories in background so we're listening again immediately.
        threading.Thread(
            target=self._store_memories_async,
            args=(user_text, reply),
            daemon=True,
        ).start()

    def _store_memories_async(self, user_text: str, reply: str):
        """Extract and store memories in a background thread."""
        try:
            facts = self.extractor.extract(user_text, reply)
            for fact in facts:
                self.memory.store(fact, metadata={"source": "conversation"})
                say_memory(f"Stored: {fact}")
        except Exception as e:
            say_memory(f"Error storing: {e}")

    def _chat(self, user_text: str, memories: list[dict]) -> str:
        """Send message to Ollama with context."""
        self._conversation_history.append({"role": "user", "content": user_text})

        # Build messages
        messages = [{"role": "system", "content": self._build_system_context(memories)}]

        # Add rolling conversation window
        window = self._conversation_history[-self.rolling_window * 2:]
        messages.extend(window)

        resp = httpx.post(
            f"{self.ollama_url}/api/chat",
            json={
                "model": self.llm_model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.7, "num_predict": 256},
            },
            timeout=120.0,
        )
        resp.raise_for_status()
        reply = resp.json()["message"]["content"]

        self._conversation_history.append({"role": "assistant", "content": reply})

        # Trim rolling history
        if len(self._conversation_history) > self.rolling_window * 2:
            self._conversation_history = self._conversation_history[-self.rolling_window * 2:]

        return reply

    def _build_system_context(self, memories: list[dict]) -> str:
        context = self._system_prompt
        if memories:
            context += "\n\n## Relevant memories about the user:\n"
            for m in memories:
                context += f"- {m['text']}\n"
        return context

    def stop(self):
        self._running = False
        try:
            self.audio.close()
        except Exception:
            pass
