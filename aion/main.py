import argparse
import asyncio
import logging
import sys
from pathlib import Path

from aion.config import Config
from aion.pipeline import AionPipeline
from aion.server import start_server

logger = logging.getLogger("aion")


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(level=level, format=fmt, datefmt="%H:%M:%S")


def cmd_start(args: argparse.Namespace) -> None:
    cfg_path = args.config
    cfg = Config.load(cfg_path)
    setup_logging(args.verbose)

    logger.info("Aion v1.0 starting with config: language=%s", cfg.language)
    logger.info("Models directory: %s", cfg.models_dir)

    pipeline = AionPipeline(cfg)

    async def run():
        runner = await start_server(pipeline, args.api_host, args.api_port)
        try:
            await pipeline.start()
        finally:
            await runner.cleanup()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        pipeline.stop()


def cmd_config(args: argparse.Namespace) -> None:
    cfg_path = args.config
    cfg = Config.load(cfg_path)
    print("Current Aion configuration:")
    print(f"  wake_word:          {cfg.wake_word}")
    print(f"  language:           {cfg.language}")
    print(f"  stt_model:          {cfg.stt_model}")
    print(f"  llm_model:          {cfg.llm_model}")
    print(f"  tts_model:          {cfg.tts_model}")
    print(f"  mic_device:         {cfg.mic_device}")
    print(f"  speaker_device:     {cfg.speaker_device}")
    print(f"  models_dir:         {cfg.models_dir}")
    print(f"  energy_threshold:   {cfg.energy_threshold}")
    print(f"  audio_sample_rate:  {cfg.audio_sample_rate}")


def cmd_test_mic(args: argparse.Namespace) -> None:
    cfg = Config.load(args.config)
    setup_logging(True)

    import sounddevice as sd
    import numpy as np

    duration = args.duration or 3

    print(f"Recording for {duration} seconds from device {cfg.mic_device}...")
    recording = sd.rec(
        int(duration * cfg.audio_sample_rate),
        samplerate=cfg.audio_sample_rate,
        channels=1,
        dtype="int16",
        device=cfg.mic_device,
    )
    sd.wait()

    energy = np.sqrt(np.mean(recording.astype(np.float64) ** 2))
    peak = np.max(np.abs(recording))
    print(f"Recording complete: {len(recording)} samples")
    print(f"  RMS energy: {energy:.1f}")
    print(f"  Peak level: {peak}")
    print(f"  {'✓ Microphone working' if peak > 100 else '✗ Microphone too quiet or not connected'}")


def cmd_test_speaker(args: argparse.Namespace) -> None:
    cfg = Config.load(args.config)
    setup_logging(True)

    import numpy as np

    samplerate = 22050
    duration = 0.5
    t = np.linspace(0, duration, int(samplerate * duration), endpoint=False)
    tone = 0.3 * np.sin(2 * np.pi * 440 * t)

    print(f"Playing 440Hz test tone on device {cfg.speaker_device}...")
    sd.play(tone, samplerate, device=cfg.speaker_device)
    sd.wait()
    print("Playback complete")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="aion",
        description="Aion v1.0 - OVYON local AI voice assistant",
    )
    parser.add_argument("--config", "-c", default=None, help="Path to YAML config file")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")

    sub = parser.add_subparsers(dest="command", required=True)

    start_parser = sub.add_parser("start", help="Start the voice assistant")
    start_parser.add_argument(
        "--api-host", default="127.0.0.1",
        help="REST API bind address (default: 127.0.0.1)"
    )
    start_parser.add_argument(
        "--api-port", type=int, default=9876,
        help="REST API port (default: 9876)"
    )
    start_parser.set_defaults(func=cmd_start)

    config_parser = sub.add_parser("config", help="Show current configuration")
    config_parser.set_defaults(func=cmd_config)

    test_mic = sub.add_parser("test-mic", help="Test microphone")
    test_mic.add_argument("--duration", "-d", type=int, default=3, help="Recording duration in seconds")
    test_mic.set_defaults(func=cmd_test_mic)

    test_spk = sub.add_parser("test-speaker", help="Test speaker")
    test_spk.set_defaults(func=cmd_test_speaker)

    args = parser.parse_args()
    args.func(args)


def cli() -> None:
    main()


if __name__ == "__main__":
    main()
