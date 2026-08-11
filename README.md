# Lina Offline Assistant

Fully local, headless companion AI. Continuous mic listening, local STT, Ollama chat, Chroma long-term memory, and Piper TTS — with a multi-panel terminal UI.

No cloud APIs required for the core loop.

## Features

- **Always-listening companion** (wake-word model kept for optional future use)
- **Local speech-to-text** via `faster-whisper`
- **Local LLM** via [Ollama](https://ollama.com) (default: `gemma3:12b`)
- **Rolling conversation memory** + **queriable long-term memory** (Chroma + Ollama embeddings)
- **Piper TTS** with speech normalization (em dashes → `...`, etc.)
- **Thinking fillers**: random pre-rendered um/hmm clips while the model thinks
- **btop-style TUI**: Discussion / System / Memory panels
- Optional **systemd user service**

## Requirements

- Linux with ALSA (`arecord` / `aplay`)
- Python 3.11+
- [Ollama](https://ollama.com) running locally
- Microphone (tested with Razer Seiren Mini)
- Speakers / headphones
- GPU recommended for the LLM (e.g. RTX 4070 Ti); Whisper can run on CPU

## Quick start

```bash
git clone https://github.com/Decentricity/lina-offline-assistant.git
cd lina-offline-assistant

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# System packages (Debian/Ubuntu)
sudo apt-get install -y portaudio19-dev

# Pull models
ollama pull gemma3:12b
ollama pull nomic-embed-text

# Piper voice
mkdir -p ~/.local/share/companion-ai/piper-voices
python3 -m piper.download_voices en_US-lessac-medium \
  --download-dir ~/.local/share/companion-ai/piper-voices

# Thinking filler sounds (100 short WAVs)
python3 scripts/generate_thinking_sounds.py

# Optional convenience commands
mkdir -p ~/bin
cp scripts/lina-on scripts/lina-off ~/bin/
chmod +x ~/bin/lina-on ~/bin/lina-off
```

Edit [`config/companion.toml`](config/companion.toml) for mic device, models, and TTS settings.

### Run

```bash
source .venv/bin/activate
python3 -m companion_ai.cli run
# or:
lina-on
```

Press **`q`** to quit the TUI. Stop a background process with `lina-off`.

### Smoke test

```bash
./smoke-test.sh
```

## Design overview

```
Mic ──► VAD (speech start)
          │
          ▼
     Record until silence
          │
          ▼
     Whisper STT ──► user text
          │
          ├─► Chroma retrieve memories
          ├─► Ollama chat (persona + rolling window + memories)
          │         ▲
          │         └── thinking fillers (aplay WAVs) while waiting
          ▼
     Piper TTS ──► speakers
          │
          └── background: extract facts → store in Chroma
```

See **[docs/DESIGN.md](docs/DESIGN.md)** for architecture details, audio exclusivity, memory, and TUI design.

## CLI

| Command | Description |
|---------|-------------|
| `python3 -m companion_ai.cli run` | Start companion (TUI if TTY, else plain) |
| `python3 -m companion_ai.cli run --plain` | Plain stdout (systemd-friendly) |
| `python3 -m companion_ai.cli test-mic` | Record 3s and check levels |
| `python3 -m companion_ai.cli status` | Service + memory count |
| `python3 -m companion_ai.cli record-wake-data` | Record wake-word examples |
| `python3 -m companion_ai.cli train-wakeword` | Train custom wake model |

Wake-word detection is **not** used in the default always-listen loop; training tools remain for future use.

## Configuration

[`config/companion.toml`](config/companion.toml):

- `audio.device` — ALSA capture device (default Razer Seiren Mini plug)
- `llm.model` / `llm.embedding_model`
- `stt.*` — Whisper size / device
- `tts.voice` / rate / volume
- `memory.db_path` / `top_k`

Runtime data (Chroma DB, Piper voices, thinking WAVs, wake models) lives under:

```text
~/.local/share/companion-ai/
```

## License

MIT — see [LICENSE](LICENSE).
