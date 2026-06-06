import logging
from typing import Callable

import numpy as np

from aion.audio import AudioCapture
from aion.config import Config

logger = logging.getLogger(__name__)


class WakeWordDetector:
    def __init__(self, config: Config, audio: AudioCapture):
        self.config = config
        self.audio = audio
        self._porcupine = None
        self._use_porcupine = False
        self._init_porcupine()

    def _init_porcupine(self) -> None:
        try:
            import pvporcupine
            self._porcupine = pvporcupine.create(
                keywords=[self.config.wake_word.lower()],
                sensitivities=[0.5],
            )
            self._use_porcupine = True
            logger.info("Porcupine wake word engine initialized for '%s'", self.config.wake_word)
        except Exception as exc:
            logger.warning("Porcupine unavailable (%s); using energy fallback", exc)
            self._use_porcupine = False

    def detect(self, audio_chunk: bytes) -> bool:
        if self._use_porcupine:
            return self._detect_porcupine(audio_chunk)
        return self._detect_energy(audio_chunk)

    def _detect_porcupine(self, audio_chunk: bytes) -> bool:
        if self._porcupine is None:
            return False
        frames = self._bytes_to_int16(audio_chunk)
        if len(frames) < self._porcupine.frame_length:
            return False
        idx = 0
        while idx + self._porcupine.frame_length <= len(frames):
            keyword_index = self._porcupine.process(frames[idx:idx + self._porcupine.frame_length])
            if keyword_index >= 0:
                return True
            idx += self._porcupine.frame_length
        return False

    def _detect_energy(self, audio_chunk: bytes) -> bool:
        energy = self.audio.energy(audio_chunk)
        is_speech = self.audio.is_speech(audio_chunk)
        if is_speech:
            logger.debug("Energy fallback VAD: energy=%.1f", energy)
        return is_speech and energy > self.config.energy_threshold * 3

    def _bytes_to_int16(self, data: bytes) -> np.ndarray:
        return np.frombuffer(data, dtype=np.int16).copy()

    def close(self) -> None:
        if self._porcupine:
            self._porcupine.delete()
            self._porcupine = None


def create_detector(config: Config, audio: AudioCapture) -> WakeWordDetector:
    return WakeWordDetector(config, audio)
