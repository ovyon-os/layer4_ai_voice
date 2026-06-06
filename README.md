# Aion v1.0 — OVYON AI Voice Assistant

Local AI voice assistant for the OVYON ecosystem, designed for **Jetson Orin Nano 8GB**.

## Pipeline

```
Mic → Wake Word Detection (Porcupine) → STT (Whisper.cpp) → NLU/LLM (Phi-3-mini) → TTS (Piper) → Speaker
```

## Features

- Wake word activation ("Aion")
- Speech-to-text via Whisper.cpp (multilingual)
- Home automation intent parsing via regex NLU
- LLM fallback via Phi-3-mini (Q4 quantized)
- Text-to-speech via Piper-TTS
- Multilingual: French, English, Fon, Yoruba
- Async pipeline with timeout handling

## Requirements

- Python >= 3.14
- Jetson Orin Nano 8GB (or any Linux system with CUDA)
- Microphone and speaker

## Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -e .

# Download models
bash scripts/download_models.sh
```

## Usage

```bash
# Start the voice assistant
aion start

# Show configuration
aion config

# Test microphone
aion test-mic

# Test speaker
aion test-speaker

# Verbose mode with debug logs
aion -v start
```

## Configuration

Edit `~/.ovyon/config.yaml` or use defaults:

```yaml
wake_word: "Aion"
language: "fr"
stt_model: "whisper-tiny"
llm_model: "Phi-3-mini-4k-instruct-q4"
tts_model: "piper-fr-fr"
```

## Project Structure

```
ai_voice/
├── aion/
│   ├── main.py          # CLI entry point
│   ├── config.py        # Pydantic configuration
│   ├── pipeline.py      # Async orchestrator
│   ├── wake_word.py     # Wake word detection
│   ├── stt.py           # Speech-to-text
│   ├── llm.py           # LLM agent
│   ├── tts.py           # Text-to-speech
│   ├── nlp.py           # Intent parsing
│   ├── languages.py     # Multilingual support
│   └── audio.py         # Audio capture/playback
├── models/              # Model storage
├── tests/               # Test suite
└── scripts/             # Utility scripts
```

## Architecture

All modules communicate via the `AionPipeline` async orchestrator in `pipeline.py`.
The pipeline runs in an asyncio event loop with non-blocking audio capture via sounddevice.

## License

MIT — OVYON Inc.
