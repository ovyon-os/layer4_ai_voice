import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Intent:
    action: str = ""
    device: str = ""
    room: str = ""
    value: Any = None
    params: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    confidence: float = 0.0


DEVICES: dict[str, list[str]] = {
    "fr": ["lumière", "lumières", "lampe", "ventilateur", "climatisation", "chauffage",
           "tv", "télévision", "musique", "volets", "porte", "portes", "radiateur",
           "thermostat", "alarme", "caméra", "prise"],
    "en": ["light", "lights", "lamp", "fan", "ac", "air conditioner", "heater",
           "tv", "television", "music", "blinds", "door", "doors", "radiator",
           "thermostat", "alarm", "camera", "outlet", "plug"],
}

ROOMS: dict[str, list[str]] = {
    "fr": ["salon", "chambre", "cuisine", "salle de bain", "garage", "bureau",
           "couloir", "entrée", "jardin", "terrasse"],
    "en": ["living room", "bedroom", "kitchen", "bathroom", "garage", "office",
           "hallway", "entrance", "garden", "patio", "terrace"],
}

ACTION_PATTERNS: dict[str, list[tuple[str, str]]] = {
    "fr": [
        (r"\ballume?\b.*", "turn_on"),
        (r"\béteins?\b.*", "turn_off"),
        (r"\bouvre?\b.*", "open"),
        (r"\bferme?\b.*", "close"),
        (r"\bverrouille?\b.*", "lock"),
        (r"\bdéverrouille?\b.*", "unlock"),
        (r"\bluminosité\b.*(\d+)", "set_brightness"),
        (r"\btempérature\b.*(\d+)", "set_temperature"),
        (r"\b(?:quel est|status|état)\b.*", "get_status"),
    ],
    "en": [
        (r"\bturn on\b.*", "turn_on"),
        (r"\bturn off\b.*", "turn_off"),
        (r"\bopen\b.*", "open"),
        (r"\bclose\b.*", "close"),
        (r"\block\b.*", "lock"),
        (r"\bunlock\b.*", "unlock"),
        (r"\bbrightness\b.*(\d+)", "set_brightness"),
        (r"\btemperature\b.*(\d+)", "set_temperature"),
        (r"\b(?:what is|status|state)\b.*", "get_status"),
    ],
}


class NLUEngine:
    def __init__(self):
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        self._compiled: dict[str, list[tuple[re.Pattern, str]]] = {}
        for lang, patterns in ACTION_PATTERNS.items():
            self._compiled[lang] = [(re.compile(pat, re.IGNORECASE), action) for pat, action in patterns]

    def parse(self, text: str, lang: str = "fr") -> Intent:
        raw = text.strip()
        intent = Intent(raw=raw)

        if not raw:
            return intent

        lower = raw.lower()
        lang_patterns = self._compiled.get(lang, self._compiled["fr"])

        for pattern, action in lang_patterns:
            match = pattern.match(lower)
            if match:
                intent.action = action
                intent.confidence = 0.8
                if match.lastindex and match.lastindex >= 1:
                    intent.value = match.group(1)
                break

        if not intent.action:
            intent.action = "unknown"
            intent.confidence = 0.1

        devices = DEVICES.get(lang, DEVICES["fr"])
        for dev in sorted(devices, key=len, reverse=True):
            if dev in lower:
                intent.device = dev
                intent.confidence = min(intent.confidence + 0.15, 1.0)
                break

        rooms = ROOMS.get(lang, ROOMS["fr"])
        for room in sorted(rooms, key=len, reverse=True):
            if room in lower:
                intent.room = room
                intent.confidence = min(intent.confidence + 0.1, 1.0)
                break

        if intent.action == "set_brightness" or intent.action == "set_temperature":
            numbers = re.findall(r"\d+", raw)
            if numbers and intent.value is None:
                intent.value = int(numbers[0])

        return intent
