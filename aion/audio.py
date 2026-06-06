import struct
from typing import Callable

import numpy as np
import sounddevice as sd
import webrtcvad

from aion.config import Config


class AudioCapture:
    def __init__(self, config: Config, callback: Callable[[bytes], None] | None = None):
        self.config = config
        self.callback = callback
        self.vad = webrtcvad.Vad(2)
        self._stream: sd.InputStream | None = None
        self._running = False

    def start(self) -> None:
        self._running = True
        self._stream = sd.InputStream(
            device=self.config.mic_device,
            samplerate=self.config.audio_sample_rate,
            channels=1,
            dtype="int16",
            blocksize=int(self.config.audio_sample_rate * self.config.vad_frame_ms / 1000),
            callback=self._read_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        self._running = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def _read_callback(self, indata: np.ndarray, frames: int, _time, _status) -> None:
        if not self._running:
            return
        raw = indata.tobytes()
        if self.callback:
            self.callback(raw)

    def is_speech(self, audio_chunk: bytes) -> bool:
        if len(audio_chunk) < 480:
            return False
        return self.vad.is_speech(audio_chunk, self.config.audio_sample_rate)

    @staticmethod
    def energy(audio_chunk: bytes) -> float:
        fmt = "<" + "h" * (len(audio_chunk) // 2)
        samples = struct.unpack(fmt, audio_chunk[:len(audio_chunk) - len(audio_chunk) % 2])
        return np.sqrt(np.mean(np.array(samples, dtype=np.float64) ** 2))


class AudioPlayback:
    def __init__(self, config: Config):
        self.config = config
        self._stream: sd.OutputStream | None = None

    def play(self, audio_data: np.ndarray, samplerate: int = 22050) -> None:
        sd.play(audio_data, samplerate, device=self.config.speaker_device)
        sd.wait()

    def play_async(self, audio_data: np.ndarray, samplerate: int = 22050) -> None:
        sd.play(audio_data, samplerate, device=self.config.speaker_device)

    def stop_playback(self) -> None:
        sd.stop()
