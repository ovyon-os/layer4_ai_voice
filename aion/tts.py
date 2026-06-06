import logging
import os
from pathlib import Path

import numpy as np

from aion.audio import AudioPlayback
from aion.config import Config
from aion.languages import SUPPORTED_LANGUAGES

logger = logging.getLogger(__name__)


class TextToSpeech:
    MODEL_MAP = {
        "fr": "piper-fr-fr",
        "en": "piper-en-us",
        "fon": "piper-fon",
        "yor": "piper-yo",
    }

    def __init__(self, config: Config, playback: AudioPlayback):
        self.config = config
        self.playback = playback
        self._piper = None
        self._current_voice = ""
        self._init_piper()

    def _init_piper(self) -> None:
        try:
            import piper
            voice = self.MODEL_MAP.get(self.config.language, self.MODEL_MAP["fr"])
            model_path = self.config.models_dir / f"{voice}.onnx"
            if not model_path.exists():
                logger.warning("Piper model not found at %s", model_path)
                return
            self._piper = piper.PiperVoice(str(model_path))
            self._current_voice = voice
            logger.info("Piper voice loaded: %s", voice)
        except Exception as exc:
            logger.error("Failed to load Piper TTS: %s", exc)

    def speak(self, text: str, lang: str | None = None) -> None:
        if self._piper is None:
            logger.warning("TTS not available, printing: %s", text)
            print(f"[Aion TTS]: {text}")
            return

        voice_key = self.MODEL_MAP.get(lang or self.config.language, self.MODEL_MAP["fr"])
        if voice_key != self._current_voice:
            self._switch_voice(voice_key)

        try:
            audio: np.ndarray = self._piper.synthesize(text, rate=self.config.piper_rate)
            self.playback.play(audio)
        except Exception as exc:
            logger.error("TTS synthesis failed: %s", exc)

    async def speak_async(self, text: str, lang: str | None = None) -> None:
        import asyncio
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self.speak, text, lang)

    def _switch_voice(self, voice_key: str) -> None:
        import piper
        model_path = self.config.models_dir / f"{voice_key}.onnx"
        if model_path.exists():
            self._piper = piper.PiperVoice(str(model_path))
            self._current_voice = voice_key
            logger.info("Switched to voice: %s", voice_key)

    def is_loaded(self) -> bool:
        return self._piper is not None
