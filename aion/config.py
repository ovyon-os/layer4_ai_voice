from pathlib import Path

from pydantic import BaseModel, Field


class Config(BaseModel):
    wake_word: str = Field(default="Aion", description="Wake word to activate the assistant")
    language: str = Field(default="fr", description="Active language (fr, en, fon, yor)")
    stt_model: str = Field(default="whisper-tiny", description="Whisper model size for STT")
    llm_model: str = Field(default="Phi-3-mini-4k-instruct-q4", description="Quantized LLM model name")
    tts_model: str = Field(default="piper-fr-fr", description="Piper TTS voice model")
    mic_device: int = Field(default=0, description="Microphone device index")
    speaker_device: int = Field(default=0, description="Speaker device index")
    energy_threshold: float = Field(default=300.0, description="VAD energy threshold")
    models_dir: Path = Field(default=Path("models"), description="Directory for model storage")
    commands_dir: str = Field(default="~/.ovyon/commands", description="Path to known commands catalog")
    vad_frame_ms: int = Field(default=30, description="VAD frame duration in ms")
    silence_timeout_s: float = Field(default=3.0, description="Seconds of silence before timeout")
    wake_word_timeout_s: float = Field(default=8.0, description="Max seconds to wait for command after wake word")
    audio_sample_rate: int = Field(default=16000, description="Audio sample rate for STT")
    piper_rate: float = Field(default=1.0, description="Piper TTS speech rate")
    llm_max_tokens: int = Field(default=256, description="Max tokens for LLM response")
    llm_temperature: float = Field(default=0.7, description="LLM sampling temperature")
    llm_top_p: float = Field(default=0.9, description="LLM top-p sampling")

    @classmethod
    def load(cls, path: str | None = None) -> "Config":
        import yaml
        base = cls()
        if path and Path(path).exists():
            with open(path, encoding="utf-8") as f:
                data = yaml.safe_load(f)
            if data:
                base = cls(**{k: v for k, v in data.items() if k in base.model_fields})
        resolved = base.model_copy()
        resolved.models_dir = resolved.models_dir.expanduser().resolve()
        return resolved
