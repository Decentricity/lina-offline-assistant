"""CLI entry point for the companion AI."""

import argparse
import os
import sys
import wave
from pathlib import Path

import tomli


CONFIG_PATH = Path(__file__).parent.parent / "config" / "companion.toml"


def load_config() -> dict:
    with open(CONFIG_PATH, "rb") as f:
        return tomli.load(f)


def cmd_run(args):
    """Start the main companion loop."""
    from .agent import CompanionAgent

    config = load_config()
    agent = CompanionAgent(config)

    use_plain = getattr(args, "plain", False) or not sys.stdout.isatty()
    if use_plain:
        agent.run()
    else:
        # Load STT before TUI so library warnings don't corrupt the display.
        agent.stt.load()
        from .ui.tui_app import run_tui
        run_tui(agent)


def cmd_test_mic(args):
    """Test microphone capture."""
    from .audio_capture import AudioCapture
    config = load_config()
    cap = AudioCapture(
        device_name=config["audio"]["device"],
        sample_rate=config["audio"]["sample_rate"],
    )
    print(f"Testing mic: {config['audio']['device']}")
    print("Recording 3 seconds...")
    audio = cap.test(duration_seconds=3.0)
    peak = max(abs(audio.min()), abs(audio.max()))
    print(f"Recorded {len(audio)} samples, peak amplitude: {peak}")
    if peak < 100:
        print("WARNING: Very low audio level. Check mic connection.")
    else:
        print("Mic appears to be working.")

    out_path = "/tmp/companion-ai-mic-test.wav"
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(config["audio"]["sample_rate"])
        wf.writeframes(audio.tobytes())
    print(f"Test recording saved to: {out_path}")


def cmd_record_wake_data(args):
    """Record wake word training data."""
    from .audio_capture import AudioCapture
    from .wakeword.train import record_examples
    config = load_config()
    cap = AudioCapture(
        device_name=config["audio"]["device"],
        sample_rate=config["audio"]["sample_rate"],
    )

    print("=== Wake Word Data Collection ===")
    print("We'll record positive examples (you saying 'Lina' or 'Hey, Lina')")
    print("and negative examples (silence/other sounds).\n")

    num = int(args.num_examples) if args.num_examples else 30
    record_examples(cap, label="positive", num_examples=num)
    print()
    record_examples(cap, label="negative", num_examples=num)


def cmd_train_wakeword(args):
    """Train the custom wake word model."""
    from .wakeword.train import train_model
    phrase = args.phrase if args.phrase else "lina"
    train_model(target_phrase=phrase)


def cmd_status(args):
    """Show companion status."""
    import subprocess
    result = subprocess.run(
        ["systemctl", "--user", "is-active", "companion-ai"],
        capture_output=True, text=True,
    )
    status = result.stdout.strip()
    print(f"Service status: {status}")

    from .memory.vector_store import MemoryStore
    config = load_config()
    store = MemoryStore(
        db_path=config["memory"]["db_path"],
        embedding_model=config["llm"]["embedding_model"],
        ollama_url=config["llm"]["ollama_url"],
    )
    print(f"Stored memories: {store.count()}")


def main():
    parser = argparse.ArgumentParser(
        prog="companion-ai",
        description="Lina - Local Companion AI",
    )
    sub = parser.add_subparsers(dest="command")

    run_parser = sub.add_parser("run", help="Start the companion (main loop)")
    run_parser.add_argument(
        "--plain",
        action="store_true",
        help="Plain stdout mode instead of panel TUI (used by systemd)",
    )
    sub.add_parser("test-mic", help="Test microphone input")

    rec_parser = sub.add_parser("record-wake-data", help="Record wake word training data")
    rec_parser.add_argument("--num-examples", type=int, default=30)

    train_parser = sub.add_parser("train-wakeword", help="Train custom wake word model")
    train_parser.add_argument("--phrase", default="lina")

    sub.add_parser("status", help="Show service status and memory count")

    args = parser.parse_args()

    commands = {
        "run": cmd_run,
        "test-mic": cmd_test_mic,
        "record-wake-data": cmd_record_wake_data,
        "train-wakeword": cmd_train_wakeword,
        "status": cmd_status,
    }

    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
