"""Local speech-to-text using faster-whisper."""

import numpy as np
import webrtcvad

from faster_whisper import WhisperModel


class WhisperSTT:
    def __init__(self, model_size: str = "base", device: str = "cuda",
                 compute_type: str = "float16"):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def load(self):
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe a numpy audio array (float32, mono, 16kHz) to text."""
        if self._model is None:
            self.load()

        segments, _ = self._model.transcribe(
            audio,
            beam_size=5,
            language="en",
            vad_filter=True,
        )
        return " ".join(seg.text.strip() for seg in segments)


class VADRecorder:
    """Record audio until silence is detected using WebRTC VAD."""

    def __init__(self, sample_rate: int = 16000, frame_duration_ms: int = 30,
                 silence_threshold: int = 50, max_duration: float = 30.0,
                 min_speech_frames: int = 15, leading_silence_grace: int = 60):
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        self.silence_threshold = silence_threshold  # ~1.5s of silence to stop
        self.max_duration = max_duration
        self.min_speech_frames = min_speech_frames  # must hear speech before stopping
        self.leading_silence_grace = leading_silence_grace  # ignore silence for first ~1.8s
        self._vad = webrtcvad.Vad(1)  # less aggressive = more sensitive to speech

    def record_until_silence(
        self,
        audio_capture,
        initial_raw_frame: bytes | None = None,
        initial_raw_frames: list[bytes] | None = None,
    ) -> np.ndarray:
        """Backward-compatible wrapper around the implementation method."""
        return self._record_until_silence_impl(
            audio_capture,
            initial_raw_frame=initial_raw_frame,
            initial_raw_frames=initial_raw_frames,
        )

    def is_speech_frame(self, raw_frame: bytes) -> bool:
        """Return True if WebRTC VAD believes this frame contains speech."""
        return self._vad.is_speech(raw_frame, self.sample_rate)

    def _record_until_silence_impl(
        self,
        audio_capture,
        initial_raw_frame: bytes | None = None,
        initial_raw_frames: list[bytes] | None = None,
    ) -> np.ndarray:
        """Record from `audio_capture` until silence after speech.

        `initial_raw_frame` (if provided) is included as the first frame and
        counts toward the grace period / speech detection.
        """
        frames: list[bytes] = []
        silent_frames = 0
        speech_frames = 0

        max_frames = int(self.max_duration * self.sample_rate / self.frame_size)

        initial = []
        if initial_raw_frames:
            initial.extend(initial_raw_frames)
        elif initial_raw_frame is not None:
            initial.append(initial_raw_frame)

        if initial:
            for fr in initial:
                frames.append(fr)
                if self.is_speech_frame(fr):
                    speech_frames += 1
                else:
                    silent_frames += 1

        for _ in range(max_frames):
            raw = audio_capture.read_frame()
            frames.append(raw)

            is_speech = self.is_speech_frame(raw)
            if is_speech:
                speech_frames += 1
                silent_frames = 0
            else:
                silent_frames += 1

            frame_index = len(frames) - 1
            past_grace = frame_index >= self.leading_silence_grace
            heard_speech = speech_frames >= self.min_speech_frames
            sustained_silence = silent_frames >= self.silence_threshold

            if past_grace and heard_speech and sustained_silence:
                break

        raw_audio = b"".join(frames)
        return np.frombuffer(raw_audio, dtype=np.int16).astype(np.float32) / 32768.0
