#!/usr/bin/env python3
"""Live wake word test — listens on the Razer Seiren Mini and prints when it detects 'Lina'."""

import sys
sys.path.insert(0, "/home/decentricity/companion-ai")

from companion_ai.audio_capture import AudioCapture
from companion_ai.wakeword.detector import WakeWordDetector

print("=== Live Wake Word Test ===")
print("Say 'Lina' or 'Hey, Lina' into the mic.")
print("Press Ctrl+C to stop.\n")

cap = AudioCapture(device_name="plughw:CARD=Mini,DEV=0", sample_rate=16000, frame_duration_ms=30)
det = WakeWordDetector(
    model_path="~/.local/share/companion-ai/wake-models/lina.onnx",
    threshold=0.7,
    cooldown_seconds=2.0,
)
det.load()
cap.open()

try:
    count = 0
    while True:
        frame = cap.read_frame()
        import numpy as np
        frame_int16 = np.frombuffer(frame, dtype=np.int16)
        if det.process_frame(frame_int16):
            count += 1
            print(f"  [#{count}] Wake word DETECTED! ✓")
except KeyboardInterrupt:
    print(f"\nStopped. Detected {count} wake word(s).")
finally:
    cap.close()
