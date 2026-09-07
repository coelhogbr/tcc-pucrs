"""Camada LLM plugavel.

Provider default: Groq (free tier, llama-3.x). Trocar de provider e adicionar
outra implementacao da Protocol `LLMClient`; nenhum caller muda. Mensagens no
formato OpenAI-compatible (`role`/`content`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol


Message = dict[str, str]  # {"role": ..., "content": ...}


@dataclass
class LLMResponse:
    """Resultado de uma chamada de geracao."""

    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    finish_reason: str | None = None
    raw: object | None = field(default=None, repr=False)


class LLMClient(Protocol):
    """Qualquer cliente LLM precisa identificar o modelo e saber gerar texto."""

    name: str
    model: str

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> LLMResponse: ...


@dataclass
class GroqClient:
    """Wrapper sobre o SDK oficial `groq`. Temperatura baixa por default (0.1)."""

    name: str = "groq"
    model: str = ""
    _client: object = field(default=None, repr=False)

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            text=choice.message.content or "",
            model=resp.model,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
            finish_reason=choice.finish_reason,
            raw=resp,
        )


def load_llm(
    provider: str | None = None,
    model: str | None = None,
) -> GroqClient:
    """Constroi um cliente LLM. Provider default vem de `LLM_PROVIDER` (ou 'groq')."""

    provider = (provider or os.environ.get("LLM_PROVIDER", "groq")).lower()

    if provider == "groq":
        # Import local: so importa o SDK quando o provider groq e usado.
        from groq import Groq

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY nao definida no ambiente.")
        model_name = model or os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
        return GroqClient(model=model_name, _client=Groq(api_key=api_key))

    raise ValueError(f"Provider LLM desconhecido: {provider!r}")
