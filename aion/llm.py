import logging
from pathlib import Path
from typing import Any

from aion.config import Config

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "Tu es Aion, l'assistant vocal intelligent de l'écosystème OVYON.\n"
    "Tu parles français, anglais, fon et yoruba.\n"
    "Tu aides à contrôler la maison intelligente.\n"
    "Réponds brièvement et naturellement (1-2 phrases maximum).\n"
    "Si la commande concerne la domotique, réponds par l'action effectuée.\n"
    "Si c'est une question générale, réponds de manière concise."
)

SYSTEM_PROMPT_EN = (
    "You are Aion, the intelligent voice assistant for the OVYON ecosystem.\n"
    "You speak English, French, Fon, and Yoruba.\n"
    "You help control the smart home.\n"
    "Respond briefly and naturally (1-2 sentences max).\n"
    "If the command is about home automation, respond with the action taken.\n"
    "If it's a general question, answer concisely."
)


class LLMEngine:
    def __init__(self, config: Config):
        self.config = config
        self._pipeline = None
        self._tokenizer = None
        self._model = None
        self._init_model()

    def _init_model(self) -> None:
        model_id = f"microsoft/{self.config.llm_model}"
        cache_dir = str(self.config.models_dir / "huggingface")
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
            logger.info("Loading LLM %s ...", model_id)
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                trust_remote_code=True,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                model_id,
                cache_dir=cache_dir,
                device_map="auto",
                torch_dtype="auto",
                trust_remote_code=True,
            )
            self._pipeline = pipeline(
                "text-generation",
                model=self._model,
                tokenizer=self._tokenizer,
            )
            logger.info("LLM loaded successfully")
        except Exception as exc:
            logger.error("Failed to load LLM %s: %s", model_id, exc)

    def process(self, text: str, context: dict[str, Any] | None = None) -> str:
        if self._pipeline is None:
            return self._fallback(text)

        ctx_str = _format_context(context or {})
        lang = context.get("language", "fr") if context else "fr"
        system = SYSTEM_PROMPT if lang == "fr" else SYSTEM_PROMPT_EN

        prompt = (
            f"<|system|>\n{system}\n<|user|>\n"
            f"Commande: {text}\nContexte: {ctx_str}\n<|assistant|>\n"
        )

        try:
            result = self._pipeline(
                prompt,
                max_new_tokens=self.config.llm_max_tokens,
                temperature=self.config.llm_temperature,
                top_p=self.config.llm_top_p,
                do_sample=True,
                pad_token_id=self._tokenizer.eos_token_id if self._tokenizer else None,
            )
            output: str = result[0]["generated_text"]
            response = output.split("<|assistant|>")[-1].strip()
            return response
        except Exception as exc:
            logger.error("LLM inference failed: %s", exc)
            return self._fallback(text)

    def _fallback(self, text: str) -> str:
        return f"Commande reçue: {text}"

    def is_loaded(self) -> bool:
        return self._pipeline is not None


def _format_context(ctx: dict[str, Any]) -> str:
    if not ctx:
        return "Aucun"
    parts = [f"{k}={v}" for k, v in ctx.items()]
    return ", ".join(parts)
