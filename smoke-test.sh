#!/usr/bin/env bash
#
# smoke-test.sh — Quick verification that all companion-ai components work.
#
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")" && pwd)"
source "$PROJ_DIR/.venv/bin/activate"
cd "$PROJ_DIR"

echo "=== Companion AI Smoke Test ==="
echo ""

# 1. Check imports
echo "[1/6] Checking Python imports..."
python3 -c "
import pyaudio, webrtcvad, faster_whisper, chromadb, httpx, tomli, openwakeword
from companion_ai.audio_capture import AudioCapture
from companion_ai.wakeword.detector import WakeWordDetector
from companion_ai.stt.whisper_engine import WhisperSTT, VADRecorder
from companion_ai.memory.vector_store import MemoryStore
from companion_ai.memory.embedder import OllamaEmbedder
from companion_ai.memory.memory_extractor import MemoryExtractor
from companion_ai.tts_engine import PiperTTS
from companion_ai.agent import CompanionAgent
print('  All imports OK')
"

# 2. Check mic
echo "[2/6] Testing microphone..."
python3 -m companion_ai.cli test-mic

# 3. Check Ollama connectivity
echo ""
echo "[3/6] Testing Ollama API..."
python3 -c "
import httpx
r = httpx.get('http://localhost:11434/api/tags', timeout=5)
models = [m['name'] for m in r.json()['models']]
print(f'  Ollama is running. Models: {models}')
assert any('nomic-embed' in m for m in models), 'nomic-embed-text not found! Run: ollama pull nomic-embed-text'
print('  Embedding model available')
"

# 4. Check embeddings work
echo ""
echo "[4/6] Testing embeddings..."
python3 -c "
from companion_ai.memory.embedder import OllamaEmbedder
e = OllamaEmbedder()
vec = e.embed('hello world')
print(f'  Embedding generated: {len(vec)} dimensions')
"

# 5. Check memory store
echo ""
echo "[5/6] Testing memory store..."
python3 -c "
from companion_ai.memory.vector_store import MemoryStore
store = MemoryStore()
store.store('This is a smoke test memory.', metadata={'source': 'test'})
results = store.query('smoke test')
print(f'  Memory stored and retrieved: {len(results)} results')
print(f'  Top result: {results[0][\"text\"][:50]}...')
"

# 6. Check Piper TTS
echo ""
echo "[6/6] Testing Piper TTS..."
python3 -c "
import subprocess, shutil
if shutil.which('piper'):
    print('  Piper binary found')
else:
    print('  WARNING: piper not on PATH. Run: pip install piper-tts')
"

echo ""
echo "=== Smoke test complete ==="
echo ""
echo "Next steps:"
echo "  1. Pull gemma3:12b:   ollama pull gemma3:12b"
echo "  2. Train wake word:   ./train-wakeword.sh"
echo "  3. Start companion:   python3 -m companion_ai.cli run"
