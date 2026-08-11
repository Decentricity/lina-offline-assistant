"""Local TTS using Piper."""

import os
import re
import subprocess
import tempfile
import unicodedata

from .audio_playback import playback_lock, play_silence, play_wav, stop_process


def normalize_for_speech(text: str) -> str:
    """Make text sound natural when spoken by Piper.

    Long dashes are replaced with an ellipsis pause. Also catches ASCII
    stand-ins Gemma often emits (`--`, spaced `-`).
    """
    text = unicodedata.normalize("NFKC", text)

    # Any Unicode dash punctuation (em/en/figure/minus/etc.)
    text = "".join(
        "..." if unicodedata.category(ch) == "Pd" else ch
        for ch in text
    )

    # ASCII stand-ins that models use as em dashes
    text = re.sub(r"\s*--+\s*", "... ", text)
    text = re.sub(r"\s+-\s+", "... ", text)

    # Collapse messy ellipsis variants into a clean spoken pause.
    text = re.sub(r"\.{3,}", "...", text)
    text = re.sub(r"\s*\.\.\.\s*", "... ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


class PiperTTS:
    def __init__(self, voice: str = "en_US-lessac-medium",
                 speaking_rate: float = 1.0, volume: float = 1.0,
                 data_dir: str = "~/.local/share/companion-ai/piper-voices"):
        self.voice = voice
        self.speaking_rate = speaking_rate
        self.volume = volume
        self.data_dir = os.path.expanduser(data_dir)

    def speak(self, text: str):
        """Synthesize text and play through default audio output."""
        text = normalize_for_speech(text)
        if not text:
            return

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            wav_path = f.name

        try:
            model = (
                self.voice
                if self.voice.endswith(".onnx")
                else os.path.join(self.data_dir, f"{self.voice}.onnx")
            )
            # Spoken text MUST come only from stdin.
            cmd = [
                "piper",
                "-m", model,
                "-f", wav_path,
                "--data-dir", self.data_dir,
                "--length_scale", str(1.0 / self.speaking_rate),
                "--volume", str(self.volume),
                "--sentence_silence", "0.45",
            ]
            proc = subprocess.run(
                cmd,
                input=text,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=60,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Piper TTS failed (exit={proc.returncode}).")

            self._play_wav(wav_path)
        finally:
            if os.path.exists(wav_path):
                os.unlink(wav_path)

    def _play_wav(self, path: str):
        """Play a WAV file using aplay, exclusive with thinking fillers."""
        # Hold the lock for the whole utterance so a filler can never overlap.
        with playback_lock():
            # Soft reset after any prior aplay kill (avoids mid-stream static).
            play_silence(0.04)
            proc = play_wav(path)
            try:
                proc.wait(timeout=300)
            except Exception:
                stop_process(proc, settle_s=0.15)
                raise
            if proc.returncode not in (0, None):
                # aplay returns 0 on success; ignore if already reaped cleanly
                if proc.returncode and proc.returncode < 0:
                    pass
