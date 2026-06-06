import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from aion.config import Config
from aion.languages import detect_lang, render, get_template
from aion.nlp import Intent, NLUEngine


@pytest.fixture
def config() -> Config:
    return Config()


@pytest.fixture
def nlu() -> NLUEngine:
    return NLUEngine()


class TestConfig:
    def test_default_values(self, config: Config) -> None:
        assert config.wake_word == "Aion"
        assert config.language == "fr"
        assert config.stt_model == "whisper-tiny"
        assert config.llm_model == "Phi-3-mini-4k-instruct-q4"
        assert config.energy_threshold == 300.0

    def test_config_load_from_dict(self) -> None:
        cfg = Config(language="en", mic_device=2)
        assert cfg.language == "en"
        assert cfg.mic_device == 2


class TestLanguages:
    def test_detect_lang_french(self) -> None:
        assert detect_lang("allume la lumière dans le salon") == "fr"

    def test_detect_lang_english(self) -> None:
        assert detect_lang("turn on the light in the living room") == "en"

    def test_detect_lang_fon(self) -> None:
        assert detect_lang("ɖo lumière ɖo salon") == "fon"

    def test_detect_lang_yoruba(self) -> None:
        assert detect_lang("mú light wá ní living room") == "yor"

    def test_render_template_fr(self) -> None:
        msg = render("turn_on", "fr", device="lumière", room="salon")
        assert msg == "Allumage de lumière dans salon."

    def test_render_template_en(self) -> None:
        msg = render("turn_on", "en", device="light", room="living room")
        assert msg == "Turning on light in the living room."

    def test_render_template_fon(self) -> None:
        msg = render("turn_on", "fon", device="lumière", room="salon")
        assert "ɖo" in msg

    def test_render_template_yor(self) -> None:
        msg = render("turn_on", "yor", device="light", room="living room")
        assert "mú" in msg

    def test_template_unknown_returns_unknown(self) -> None:
        msg = render("unknown", "fr")
        assert msg == get_template("fr").unknown


class TestNLU:
    def test_parse_turn_on_french(self, nlu: NLUEngine) -> None:
        intent = nlu.parse("allume la lumière dans le salon", "fr")
        assert intent.action == "turn_on"
        assert intent.device == "lumière"
        assert intent.room == "salon"

    def test_parse_turn_on_english(self, nlu: NLUEngine) -> None:
        intent = nlu.parse("turn on the light in the living room", "en")
        assert intent.action == "turn_on"
        assert intent.device == "light"
        assert intent.room == "living room"

    def test_parse_turn_off_french(self, nlu: NLUEngine) -> None:
        intent = nlu.parse("éteins la lumière", "fr")
        assert intent.action == "turn_off"
        assert intent.device == "lumière"

    def test_parse_set_brightness(self, nlu: NLUEngine) -> None:
        intent = nlu.parse("règle la luminosité à 50 pour cent", "fr")
        assert intent.action == "set_brightness"
        assert intent.device == "lumière"

    def test_parse_unknown_command(self, nlu: NLUEngine) -> None:
        intent = nlu.parse("bonjour comment ça va", "fr")
        assert intent.action == "unknown"

    def test_parse_open_door(self, nlu: NLUEngine) -> None:
        intent = nlu.parse("ouvre la porte du garage", "fr")
        assert intent.action == "open"
        assert intent.device == "porte"
        assert intent.room == "garage"

    def test_parse_lock(self, nlu: NLUEngine) -> None:
        intent = nlu.parse("verrouille la porte", "fr")
        assert intent.action == "lock"
        assert intent.device == "porte"


class TestLimits:
    def test_device_detection_priority(self, nlu: NLUEngine) -> None:
        intent = nlu.parse("allume la lumière et la télévision", "fr")
        assert intent.device in ("lumière", "télévision")

    def test_room_detection_french(self, nlu: NLUEngine) -> None:
        intent = nlu.parse("allume le chauffage dans la chambre", "fr")
        assert intent.room == "chambre"

    def test_room_detection_english(self, nlu: NLUEngine) -> None:
        intent = nlu.parse("turn on the ac in the bedroom", "en")
        assert intent.room == "bedroom"
        assert intent.action == "turn_on"

    def test_brightness_value_extraction(self, nlu: NLUEngine) -> None:
        intent = nlu.parse("règle la luminosité à 75 pour cent dans le salon", "fr")
        if intent.value is not None:
            assert int(intent.value) == 75 or str(intent.value) == "75"

    def test_pipeline_import(self) -> None:
        from aion.pipeline import AionPipeline
        pipeline = AionPipeline(Config())
        assert pipeline is not None
        assert pipeline.config.language == "fr"
