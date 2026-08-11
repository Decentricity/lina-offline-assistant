#!/usr/bin/env python3
"""Generate 100 Piper 'thinking filler' WAV clips for Lina.

Only use phrases Piper can pronounce naturally (avoid letter-spelled
consonant runs like 'nnnn' / 'mmmmmh' which become 'en en' / 'em aitch').
"""

from __future__ import annotations

import os
import subprocess
import wave
from pathlib import Path

OUT_DIR = Path(os.path.expanduser("~/.local/share/companion-ai/thinking-sounds"))
VOICE = "en_US-lessac-medium"
DATA_DIR = Path(os.path.expanduser("~/.local/share/companion-ai/piper-voices"))
MODEL_PATH = DATA_DIR / f"{VOICE}.onnx"

# Exactly 100 pronounceable fillers. Prefer real words / common vocalizations
# that espeak-ng phonemizes correctly.
BASE_TEXTS = [
    # um / uhm
    "um",
    "umm",
    "ummm",
    "uhm",
    "uhmm",
    "uhmmm",
    "um um",
    "uhm uhm",
    "um... um",
    "uhm... uhm",
    # uh
    "uh",
    "uhh",
    "uhhh",
    "uh uh",
    "uh... uh",
    "uh... um",
    "um... uh",
    "uh... hmm",
    # er / erm
    "er",
    "err",
    "errr",
    "erm",
    "ermm",
    "ermmm",
    "er... er",
    "erm... erm",
    "er... um",
    "erm... hmm",
    # hmm / hum
    "hmm",
    "hmmm",
    "hmmmm",
    "hum",
    "humm",
    "hummm",
    "hmm hmm",
    "hmm... hmm",
    "hmm... um",
    "hmm... uh",
    # ah / oh
    "ah",
    "ahh",
    "ahhh",
    "oh",
    "ohh",
    "ohhh",
    "ah... um",
    "oh... hmm",
    "ah... hmm",
    "oh... um",
    # soft affirm / think
    "mhm",
    "mmhmm",
    "uh huh",
    "ah huh",
    "yeah",
    "yeaaah",
    "right",
    "riiight",
    "okay",
    "okaay",
    # drawn well / so
    "well",
    "weell",
    "weeell",
    "so",
    "soo",
    "sooo",
    "well... um",
    "so... um",
    "well... hmm",
    "so... hmm",
    # short thinking phrases
    "um, okay",
    "uh, okay",
    "hmm, okay",
    "um, right",
    "uh, right",
    "hmm, right",
    "er, well",
    "erm, well",
    "uh, hang on",
    "um, hang on",
    "hmm, let's see",
    "um, let's see",
    "uh, let me think",
    "um, one second",
    "hmm, one second",
    "uh, hold on",
    "um, hold on",
    "hmm, alright",
    "um, alright",
    "er, let's see",
    "okay, um",
    "right, um",
    "well, um",
    "so, um",
    "okay, hmm",
    "right, hmm",
    "well, hmm",
    "so, hmm",
    "um, just a moment",
    "uh, just a moment",
    "hmm, just a moment",
    "um, give me a sec",
]


def wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def piper_synth(text: str, length_scale: float, out: Path) -> None:
    # Spoken text MUST come only from stdin. Never invent flags like --download-dir.
    cmd = [
        "piper",
        "-m", str(MODEL_PATH),
        "-f", str(out),
        "--data-dir", str(DATA_DIR),
        "--length_scale", str(length_scale),
        "--volume", "0.8",
    ]
    proc = subprocess.run(
        cmd,
        input=text,
        text=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        timeout=60,
    )
    if proc.returncode != 0 or not out.exists():
        raise RuntimeError(f"Piper failed for {text!r}: {proc.stderr}")


def main():
    assert len(BASE_TEXTS) == 100, f"Need 100 texts, got {len(BASE_TEXTS)}"
    assert MODEL_PATH.exists(), f"Missing voice model: {MODEL_PATH}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Generating 100 pronounceable thinking sounds -> {OUT_DIR}")
    durations = []
    for i, text in enumerate(BASE_TEXTS, start=1):
        out = OUT_DIR / f"think_{i:03d}.wav"
        # Mild slowdown for natural drawn-out fillers.
        scale = 1.9 if len(text) <= 6 else 1.5
        piper_synth(text, scale, out)
        actual = wav_duration(out)
        durations.append(actual)
        print(f"  [{i:03d}] {actual:5.2f}s  {text!r}")
    print(
        f"Done. avg={sum(durations)/len(durations):.2f}s "
        f"min={min(durations):.2f}s max={max(durations):.2f}s"
    )


if __name__ == "__main__":
    main()
