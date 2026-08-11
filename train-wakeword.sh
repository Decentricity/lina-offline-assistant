#!/usr/bin/env bash
#
# train-wakeword.sh — Dead-simple script to train Lina's wake word on YOUR voice.
#
# Usage:
#   ./train-wakeword.sh
#
# What it does:
#   1. Records 30 positive examples (you saying "Lina" or "Hey, Lina")
#   2. Records 30 negative examples (silence / random speech that is NOT "Lina")
#   3. Trains a custom wake-word model and saves it for the companion to use.
#
# Requirements: Razer Seiren Mini plugged in, companion-ai venv set up.
#
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$PROJ_DIR/.venv"

echo "============================================"
echo "   Lina Wake Word Training"
echo "============================================"
echo ""
echo "This will train the wake word detector to recognize YOUR voice"
echo "saying 'Lina' or 'Hey, Lina'."
echo ""
echo "You'll need to:"
echo "  1. Say 'Lina' or 'Hey, Lina' 30 times (press Enter before each)"
echo "  2. Then stay silent or say other things 30 times (negative examples)"
echo ""
echo "Total time: ~5-10 minutes"
echo ""
read -p "Ready? Press Enter to start..."

source "$VENV/bin/activate"

echo ""
echo "=== Step 1/3: Recording positive examples ==="
echo "(Say 'Lina' or 'Hey, Lina' after pressing Enter each time)"
echo ""
python3 -m companion_ai.cli record-wake-data --num-examples 30

echo ""
echo "=== Step 2/3: Training the model ==="
echo "(This may take a few minutes...)"
echo ""
python3 -m companion_ai.cli train-wakeword --phrase lina

echo ""
echo "============================================"
echo "   Done! Wake word model trained."
echo "============================================"
echo ""
echo "You can now start the companion with:"
echo "  systemctl --user start companion-ai"
echo "  # or manually:"
echo "  source .venv/bin/activate && python3 -m companion_ai.cli run"
echo ""
