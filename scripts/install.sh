#!/usr/bin/env bash
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$PROJ_DIR/.venv"
DATA_DIR="$HOME/.local/share/companion-ai"

echo "==> Creating venv (if needed)"
if [[ ! -d "$VENV" ]]; then
  python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

echo "==> Installing Python dependencies"
pip install --upgrade pip
pip install -r "$PROJ_DIR/requirements.txt"
pip install "setuptools<71"  # webrtcvad needs pkg_resources on some systems

echo "==> Creating data directories"
mkdir -p "$DATA_DIR"/{wake-models,chroma,wake-training-data/positive,wake-training-data/negative,piper-voices,thinking-sounds}

echo "==> Pulling Ollama models"
ollama pull nomic-embed-text || echo "WARNING: pull nomic-embed-text manually"
ollama pull gemma3:12b || echo "WARNING: pull gemma3:12b manually (or change config/companion.toml)"

echo "==> Downloading Piper voice (en_US-lessac-medium)"
python3 -m piper.download_voices en_US-lessac-medium \
  --download-dir "$DATA_DIR/piper-voices" || \
  echo "WARNING: Piper voice download may need manual intervention."

echo "==> Generating thinking filler sounds"
python3 "$PROJ_DIR/scripts/generate_thinking_sounds.py" || \
  echo "WARNING: thinking sound generation failed"

echo "==> Installing ~/bin helpers"
mkdir -p "$HOME/bin"
install -m 755 "$PROJ_DIR/scripts/lina-on" "$HOME/bin/lina-on"
install -m 755 "$PROJ_DIR/scripts/lina-off" "$HOME/bin/lina-off"
# Point helpers at this checkout
sed -i "s|^ROOT=.*|ROOT=\"$PROJ_DIR\"|" "$HOME/bin/lina-on" 2>/dev/null || true
# Prefer env override in installed script
cat > "$HOME/bin/lina-on" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export LINA_ROOT="$PROJ_DIR"
exec "$PROJ_DIR/scripts/lina-on" "\$@"
EOF
chmod +x "$HOME/bin/lina-on"

echo "==> Optional: systemd user service"
mkdir -p "$HOME/.config/systemd/user"
cp "$PROJ_DIR/systemd/companion-ai.service" "$HOME/.config/systemd/user/"
systemctl --user daemon-reload || true
echo "Enable with: systemctl --user enable --now companion-ai"

echo "==> Done! Run: lina-on"
