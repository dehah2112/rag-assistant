"""Fournisseurs de LLM interchangeables. Chaque fournisseur renvoie (texte, usage)."""
from __future__ import annotations

from typing import Protocol

import httpx

from .config import Settings


class LLM(Protocol):
    def generate(self, system: str, user: str) -> tuple[str, dict]: ...


class AnthropicLLM:
    def __init__(self, settings: Settings):
        import anthropic

        self.client = anthropic.Anthropic(api_key=settings.llm_api_key or None, timeout=settings.llm_timeout)
        self.model = settings.llm_model or "claude-haiku-5-5"

    def generate(self, system: str, user: str) -> tuple[str, dict]:
        r = self.client.messages.create(
            model=self.model,
            max_tokens=600,
            temperature=0,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return text, {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}


class OpenAICompatLLM:
    """API compatible OpenAI (Ollama en local, ou tout fournisseur compatible)."""

    def __init__(self, settings: Settings):
        self.url = settings.llm_base_url.rstrip("/") + "/chat/completions"
        self.model = settings.llm_model or "llama3.2"
        self.headers = {"Authorization": f"Bearer {settings.llm_api_key or 'none'}"}
        self.timeout = settings.llm_timeout

    def generate(self, system: str, user: str) -> tuple[str, dict]:
        r = httpx.post(
            self.url,
            headers=self.headers,
            timeout=self.timeout,
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        r.raise_for_status()
        data = r.json()
        u = data.get("usage", {})
        return data["choices"][0]["message"]["content"], {
            "input_tokens": u.get("prompt_tokens"),
            "output_tokens": u.get("completion_tokens"),
        }


def build_llm(settings: Settings) -> LLM | None:
    if settings.llm_provider == "anthropic":
        return AnthropicLLM(settings)
    if settings.llm_provider == "openai":
        return OpenAICompatLLM(settings)
    return None  # mode "none" : réponse extractive, sans LLM
