# Design: Lina Offline Assistant

## Goals

1. **Fully local** — speech in, speech out, LLM, and memory without cloud APIs.
2. **Headless-friendly** — works on a machine without a GUI; TUI when a terminal is available.
3. **Companion tone** — conversational persona (“Lina”), not a coding agent.
4. **Low friction** — always listening while on; no wake-word required in the default loop.

## High-level architecture

```mermaid
flowchart TB
  subgraph capture [Audio capture]
    Mic[Microphone ALSA]
    VAD[WebRTC VAD]
    Mic --> VAD
  end

  subgraph understand [Understand]
    STT[faster-whisper]
    MemQ[Chroma query]
    Emb[Ollama embeddings]
  end

  subgraph reason [Reason]
    LLM[Ollama chat gemma3]
    Roll[Rolling history]
    Persona[System prompt]
  end

  subgraph speak [Speak]
    Norm[Speech normalize]
    Piper[Piper TTS]
    Fill[Thinking WAV fillers]
    Aplay[aplay exclusive lock]
  end

  subgraph remember [Remember]
    Extract[Memory extractor]
    MemW[Chroma store]
  end

  VAD -->|utterance| STT
  STT --> MemQ
  Emb --> MemQ
  MemQ --> LLM
  Persona --> LLM
  Roll --> LLM
  STT -->|thinking starts| Fill
  Fill --> Aplay
  LLM -->|reply ready| Norm
  Norm --> Piper
  Piper --> Aplay
  LLM --> Extract
  Extract --> MemW
```

### Runtime loop (`CompanionAgent`)

1. Continuously read mic frames.
2. While TTS recently finished, ignore frames briefly (anti self-hearing).
3. Keep a short **pre-roll** buffer so the start of an utterance is not clipped.
4. On VAD speech: record until silence → Whisper → print user text.
5. During LLM+memory work: show thinking spinner + play random thinking fillers.
6. Speak reply via Piper (exclusive audio lock).
7. Extract facts in a **background thread** so listening resumes immediately.

## Components

| Module | Role |
|--------|------|
| `audio_capture.py` | PyAudio/ALSA capture; ALSA C-stderr diverted into System panel during open |
| `stt/whisper_engine.py` | `faster-whisper` + VAD recorder |
| `memory/*` | Ollama embedder, Chroma store, LLM fact extraction |
| `agent.py` | Orchestrator |
| `tts_engine.py` | Piper synth + speech normalization |
| `thinking_filler.py` | Random um/hmm WAV sequence with long gaps |
| `audio_playback.py` | Shared `aplay` lock / clean stop / silence flush |
| `ui/tui_app.py` | Textual 3-panel UI |
| `wakeword/*` | Custom detector + training (optional; unused in default loop) |

## Audio design

### Exclusive playback

Killing `aplay` mid-stream while starting another playback on the same speakers can produce **loud static**. Mitigations:

- Global `RLock` so fillers and TTS never overlap.
- Thinking filler holds the lock for the entire clip.
- On stop: terminate → wait → settle sleep → optional short silence WAV → then TTS.

### Self-hearing

While Lina speaks, mic frames are ignored for a short tail after TTS ends. Thinking fillers run only during the blocked “thinking” section of an interaction (main listen loop is not reading frames).

### Speech normalization

Before Piper:

- Unicode dash punctuation → `...`
- ASCII `--` and spaced `-` → `...`
- Piper `--sentence_silence` for audible pauses

Display text can still show the model’s original punctuation; normalization applies to **spoken** text.

## Memory

- **Rolling window**: last N turns in the Ollama chat messages.
- **Long-term**: Chroma persistent DB under `~/.local/share/companion-ai/chroma`.
- Embeddings via Ollama `/api/embed` (`nomic-embed-text`).
- After each reply, a second small LLM call extracts JSON facts; storage is async.

## UI

Textual app (when stdout is a TTY):

| Panel | Content | Color |
|-------|---------|--------|
| Discussion | `[User]` / `[Lina]` | white |
| System | status, ALSA noise, errors | dark blue |
| Memory | stored facts | pink |

`--plain` or non-TTY falls back to colored stdout (for systemd).

OS-level ALSA/JACK messages write to fd 2; capture is scoped around mic open so Textual startup is not broken by a global stderr redirect.

## Models (defaults)

| Role | Default | Notes |
|------|---------|--------|
| Chat | `gemma3:12b` | Fits ~12GB VRAM; conversational |
| Embeddings | `nomic-embed-text` | Local vectors for Chroma |
| STT | Whisper `base` on CPU | Leaves GPU to the LLM |
| TTS | Piper `en_US-lessac-medium` | Offline neural voice |

## Wake word (optional / future)

Training and detector code remain (`train-wakeword.sh`, `wakeword/`). Default product loop is **always listen**. Wake-word models can be reattached without redesigning memory/TTS.

## Data layout

```text
~/.local/share/companion-ai/
  chroma/           # long-term memory DB
  piper-voices/     # .onnx voice
  thinking-sounds/  # think_001.wav … think_100.wav
  wake-models/      # optional
  wake-training-data/
```

## Non-goals

- Cloud STT/TTS/LLM
- Desktop GUI chrome
- Coding-agent tooling (separate stack; Lina is a companion)
