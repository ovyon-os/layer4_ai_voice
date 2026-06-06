import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from typing import Any

import numpy as np

from aion.audio import AudioCapture, AudioPlayback
from aion.config import Config
from aion.languages import detect_lang, render
from aion.llm import LLMEngine
from aion.nlp import NLUEngine
from aion.stt import SpeechToText
from aion.tts import TextToSpeech
from aion.wake_word import WakeWordDetector

logger = logging.getLogger(__name__)


class AionPipeline:
    def __init__(self, config: Config):
        self.config = config
        self._running = False
        self._paused = False

        self.playback = AudioPlayback(config)
        self.audio = AudioCapture(config, callback=self._on_audio_chunk)
        self.wake = WakeWordDetector(config, self.audio)
        self.stt = SpeechToText(config)
        self.nlu = NLUEngine()
        self.llm = LLMEngine(config)
        self.tts = TextToSpeech(config, self.playback)

        self._audio_buffer = bytearray()
        self._last_speech_time = 0.0
        self._is_listening = False

    async def start(self) -> None:
        logger.info("Aion pipeline starting...")
        self._running = True
        self.audio.start()
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._greet)
        logger.info("Aion is listening for wake word...")
        try:
            while self._running:
                await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            pass
        finally:
            self._shutdown()

    def stop(self) -> None:
        logger.info("Stopping Aion pipeline...")
        self._running = False

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def _on_audio_chunk(self, chunk: bytes) -> None:
        if self._paused or not self._running:
            return

        if not self._is_listening:
            if self.wake.detect(chunk):
                logger.info("Wake word detected!")
                self._is_listening = True
                self._audio_buffer.clear()
                self._last_speech_time = time.time()
                asyncio.run_coroutine_threadsafe(
                    self._on_wake_detected(), asyncio.get_event_loop()
                )
        else:
            self._audio_buffer.extend(chunk)
            now = time.time()
            if self.audio.is_speech(chunk):
                self._last_speech_time = now
            elif now - self._last_speech_time > self.config.silence_timeout_s:
                elapsed = now - self._last_speech_time
                if elapsed > self.config.wake_word_timeout_s:
                    logger.debug("Command timeout after wake word")
                    self._reset_listening()
                    asyncio.run_coroutine_threadsafe(
                        self._on_timeout(), asyncio.get_event_loop()
                    )

    def _reset_listening(self) -> None:
        self._is_listening = False
        self._audio_buffer.clear()

    def _greet(self) -> None:
        lang = self.config.language
        msg = render("wake_greeting", lang)
        self.tts.speak(msg, lang)

    async def _on_wake_detected(self) -> None:
        await self._process_command_after_wake()

    async def _on_timeout(self) -> None:
        lang = self.config.language
        msg = render("no_command", lang)
        await self._speak_and_log(msg, lang)

    async def _process_command_after_wake(self) -> None:
        await asyncio.sleep(self.config.silence_timeout_s)

        audio_data = bytes(self._audio_buffer)
        self._reset_listening()

        if not audio_data or len(audio_data) < 4800:
            logger.debug("No speech detected after wake word")
            return

        lang = self.config.language
        text = await self._transcribe(audio_data, lang)
        if not text:
            return

        lang = detect_lang(text)

        logger.info("User said: %s (lang=%s)", text, lang)

        intent = self.nlu.parse(text, lang)

        if intent.action != "unknown":
            response = self._execute_intent(intent, lang)
        else:
            response = await self._llm_process(text, lang)

        await self._speak_and_log(response, lang)

    def _execute_intent(self, intent: Any, lang: str) -> str:
        if intent.action in ("turn_on", "turn_off", "open", "close",
                             "lock", "unlock", "get_status", "set_brightness", "set_temperature"):
            template_key = intent.action
            kwargs = {
                "device": intent.device or "appareil",
                "room": intent.room or "maison",
            }
            if intent.value is not None:
                kwargs["value"] = intent.value
            if intent.action == "get_status":
                kwargs["status"] = "allumé" if lang == "fr" else "on"
            return render(template_key, lang, **kwargs)
        return render("unknown", lang)

    async def _transcribe(self, audio_data: bytes, lang: str) -> str:
        loop = asyncio.get_event_loop()
        audio_float = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        return await loop.run_in_executor(None, self.stt.transcribe, audio_float, lang)

    async def _llm_process(self, text: str, lang: str) -> str:
        loop = asyncio.get_event_loop()
        context = {"language": lang}
        return await loop.run_in_executor(None, self.llm.process, text, context)

    async def _speak_and_log(self, text: str, lang: str) -> None:
        logger.info("Aion says: %s", text)
        await self.tts.speak_async(text, lang)

    def _shutdown(self) -> None:
        logger.info("Aion shutdown complete")
        self.audio.stop()
        self.playback.stop_playback()
        self.wake.close()
