import logging
from pathlib import Path

import numpy as np

from aion.config import Config
from aion.languages import LANG_CODES

logger = logging.getLogger(__name__)


class SpeechToText:
    def __init__(self, config: Config):
        self.config = config
        self._model = None
        self._init_model()

    def _init_model(self) -> None:
        model_path = self.config.models_dir / f"ggml-{self.config.stt_model}.bin"
        if not model_path.exists():
            logger.warning("Whisper model not found at %s; STT will fail", model_path)
            return
        try:
            import whisper_cpp
            self._model = whisper_cpp.Whisper(
                model_path=str(model_path),
                n_threads=4,
            )
            logger.info("Whisper model loaded from %s", model_path)
        except Exception as exc:
            logger.error("Failed to load Whisper model: %s", exc)

    def transcribe(self, audio_data: np.ndarray | bytes, lang: str | None = None) -> str:
        if self._model is None:
            return ""

        lang_code = LANG_CODES.get(lang or self.config.language, "fra")

        if isinstance(audio_data, bytes):
            audio_data = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0

        if audio_data.ndim > 1:
            audio_data = audio_data.mean(axis=1)

        try:
            result = self._model.transcribe(
                audio_data,
                language=lang_code,
                n_threads=4,
            )
            text = result.get("text", "").strip()
            logger.debug("STT result: %s", text)
            return text
        except Exception as exc:
            logger.error("Transcription failed: %s", exc)
            return ""

    def is_loaded(self) -> bool:
        return self._model is not None
