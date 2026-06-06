import re
from dataclasses import dataclass


SUPPORTED_LANGUAGES = {"fr", "en", "fon", "yor"}

LANG_CODES = {
    "fr": "fra",
    "en": "eng",
    "fon": "fon",
    "yor": "yor",
}


@dataclass
class ResponseTemplate:
    turn_on: str
    turn_off: str
    set_brightness: str
    lock: str
    unlock: str
    open_: str
    close_: str
    get_status: str
    set_temperature: str
    unknown: str
    wake_greeting: str
    no_command: str


TEMPLATES: dict[str, ResponseTemplate] = {
    "fr": ResponseTemplate(
        turn_on="Allumage de {device} dans {room}.",
        turn_off="Extinction de {device} dans {room}.",
        set_brightness="Luminosité de {device} réglée à {value}% dans {room}.",
        lock="Verrouillage de {device}.",
        unlock="Déverrouillage de {device}.",
        open_="Ouverture de {device} dans {room}.",
        close_="Fermeture de {device} dans {room}.",
        get_status="{device} est {status} dans {room}.",
        set_temperature="Température de {device} réglée à {value}°C dans {room}.",
        unknown="Désolé, je n'ai pas compris la commande.",
        wake_greeting="Bonjour, je suis Aion. Comment puis-je vous aider ?",
        no_command="Je n'ai pas entendu de commande. Au revoir.",
    ),
    "en": ResponseTemplate(
        turn_on="Turning on {device} in the {room}.",
        turn_off="Turning off {device} in the {room}.",
        set_brightness="Brightness of {device} set to {value}% in the {room}.",
        lock="Locking {device}.",
        unlock="Unlocking {device}.",
        open_="Opening {device} in the {room}.",
        close_="Closing {device} in the {room}.",
        get_status="{device} is {status} in the {room}.",
        set_temperature="Temperature of {device} set to {value}°C in the {room}.",
        unknown="Sorry, I didn't understand the command.",
        wake_greeting="Hello, I am Aion. How can I help you?",
        no_command="I didn't hear a command. Goodbye.",
    ),
    "fon": ResponseTemplate(
        turn_on="Ɖo {device} ɖo {room}.",
        turn_off="Tlɔ́n {device} ɖo {room}.",
        set_brightness="Hwesivɔ {device} ɖo {value}% ɖo {room}.",
        lock="Sɔ́ {device}.",
        unlock="Hún {device}.",
        open_="Ɖó {device} ɖo {room}.",
        close_="Xwé {device} ɖo {room}.",
        get_status="{device} ɖo {status} ɖo {room}.",
        set_temperature="Wíwì {device} ɖo {value}°C ɖo {room}.",
        unknown="Xwé ó, n'ma se nu e ɖo na ɖo ɖo.",
        wake_greeting="Akwaba, nyɛ Aion. Náɖó alɔkɛ nǎ we?",
        no_command="N'ma se núɖowu wa. Bye.",
    ),
    "yor": ResponseTemplate(
        turn_on="Ń mú {device} wá ní {room}.",
        turn_off="Pa {device} ní {room}.",
        set_brightness="Ìmọ́lẹ̀ {device} tì {value}% ní {room}.",
        lock="Tí {device} pa.",
        unlock="Ṣí {device}.",
        open_="Ṣí {device} ní {room}.",
        close_="Tí {device} ní {room}.",
        get_status="{device} wà ní {status} ní {room}.",
        set_temperature="Ìwọ̀n-òtùtù {device} tì {value}°C ní {room}.",
        unknown="Má binu, ǹ ṣé àṣẹ̀ yè mí.",
        wake_greeting="É káàrò, èmi ni Aion. Báwo ni mo ṣe lè ràn ọ́ lọ́wọ́?",
        no_command="Ǹ gbọ́ àṣẹ̀ kan. Ò dábọ̀.",
    ),
}


LANG_FALLBACK = {
    "fr": ("fr", "en"),
    "en": ("en", "fr"),
    "fon": ("fon", "fr", "en"),
    "yor": ("yor", "en", "fr"),
}

FRENCH_WORDS = {
    "allume", "allumer", "éteins", "éteindre", "ouvre", "ouvrir", "ferme", "fermer",
    "verrouille", "verrouiller", "déverrouille", "déverrouiller", "lumière", "lumieres",
    "température", "climatisation", "chauffage", "musique", "volets", "porte", "portes",
    "salon", "chambre", "cuisine", "salle", "bain", "garage", "dehors", "dedans",
}

ENGLISH_WORDS = {
    "the", "turn", "on", "off", "open", "close", "lock", "unlock", "light", "lights",
    "temperature", "ac", "heating", "music", "blinds", "door", "doors",
    "living", "room", "bedroom", "kitchen", "bathroom", "garage", "outside", "inside",
    "please", "thank", "set", "brightness",
}

FON_WORDS = {
    "ɖo", "tlɔ́n", "xwé", "hún", "sɔ́", "ɖó", "hwesivɔ", "wíwì", "núɖowu",
    "akwaba", "alɔkɛ", "se", "ɖo", "gbe", "awe", "hwè",
}

YOR_WORDS = {
    "mú", "wá", "pa", "ṣí", "tì", "ìmọ́lẹ̀", "iwọ̀n", "òtùtù", "aṣẹ",
    "kásaàrọ", "báwo", "ràn", "lọ́wọ́", "dábọ̀", "sìlẹ̀",
}


def detect_lang(text: str) -> str:
    tokens = set(re.findall(r"[a-zà-ÿɖɛɔƉƐƆ́ìíòóùú]+", text.lower()))
    scores = {"fon": 0, "yor": 0, "fr": 0, "en": 0}

    scores["fon"] = len(tokens & FON_WORDS) * 3
    scores["yor"] = len(tokens & YOR_WORDS) * 3
    scores["fr"] = len(tokens & FRENCH_WORDS)
    scores["en"] = len(tokens & ENGLISH_WORDS)

    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "fr"
    return best


def get_template(lang: str) -> ResponseTemplate:
    return TEMPLATES.get(lang, TEMPLATES["en"])


def render(template_key: str, lang: str, **kwargs) -> str:
    tpl = get_template(lang)
    msg = getattr(tpl, template_key, tpl.unknown)
    try:
        return msg.format(**kwargs)
    except KeyError:
        return msg
