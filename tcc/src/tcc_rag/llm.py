"""Camada LLM plugavel.

Providers: Groq e Anthropic (Claude), escolhidos via env `LLM_PROVIDER`. Trocar
de provider e adicionar outra implementacao da Protocol `LLMClient`; nenhum
caller muda. Mensagens no formato `role`/`content`. O que varia por modelo sai
do ambiente: `GROQ_MODEL` e `GROQ_REASONING_EFFORT`.

Aqui tambem mora o vocabulario de parada de cada provider: `is_truncated`
traduz o `finish_reason` para "o provider cortou no teto de tokens", e
`generate` recusa conteudo vazio em vez de deixa-lo passar como resposta.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol


Message = dict[str, str]  # {"role": ..., "content": ...}

# Teto de tokens de saida. Medido em `openai/gpt-oss-20b`: uma chamada em
# `reasoning_effort=medium` gastou 810 tokens de completion, 644 (80%) so em
# raciocinio invisivel. Com o teto antigo de 1024 sobrava quase nada para a
# resposta; 4096 da folga de 5x sobre o pior orcamento observado.
DEFAULT_MAX_TOKENS = 4096

# Esforco de raciocinio dos modelos que raciocinam antes de responder. O mais
# baixo e o default: no mesmo modelo, `low` gastou 98 tokens de raciocinio
# contra 644 de `medium`, e a resposta ficou do mesmo tamanho.
REASONING_EFFORT_LOW = "low"

# Como cada provider diz "parei porque bati no teto de tokens".
TRUNCATION_REASONS = frozenset({"length", "max_tokens"})


class GenerationError(RuntimeError):
    """O provider respondeu, mas nao gerou resposta utilizavel."""


def is_truncated(finish_reason: str | None) -> bool:
    """Se o provider cortou a geracao no teto de tokens de saida.

    Truncagem de *geracao* — nao confundir com a de embedding, a de contexto
    nem com descarte de linha na montagem da resposta.
    """
    return (finish_reason or "").lower() in TRUNCATION_REASONS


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
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> LLMResponse: ...


@dataclass
class GroqClient:
    """Wrapper sobre o SDK oficial `groq`. Temperatura baixa por default (0.1).

    `reasoning_effort` vale para os modelos que raciocinam (`openai/gpt-oss-*`,
    `qwen3-*`) e e o que decide quanto do teto de tokens sobra para a resposta.
    Modelo que nao raciocina recusa o parametro: `None` omite o parametro, e e
    o que `GROQ_REASONING_EFFORT` vazio produz em `load_llm`.
    """

    name: str = "groq"
    model: str = ""
    reasoning_effort: str | None = REASONING_EFFORT_LOW
    _client: object = field(default=None, repr=False)

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.1,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> LLMResponse:
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        resp = self._client.chat.completions.create(**kwargs)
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


@dataclass
class AnthropicClient:
    """Wrapper sobre o SDK oficial `anthropic` (Claude). Thinking desligado e sem
    temperatura: Sonnet 5 rejeita `temperature`, e a tarefa e resumo direto."""

    name: str = "anthropic"
    model: str = ""
    _client: object = field(default=None, repr=False)

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.1,  # ignorado: Sonnet 5 nao aceita sampling
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> LLMResponse:
        # A API da Claude leva `system` separado; messages so tem user/assistant.
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        kwargs: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": m["role"], "content": m["content"]}
                for m in messages
                if m["role"] != "system"
            ],
            "thinking": {"type": "disabled"},
        }
        if system:
            kwargs["system"] = system
        resp = self._client.messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if b.type == "text")
        usage = getattr(resp, "usage", None)
        pt = getattr(usage, "input_tokens", None)
        ct = getattr(usage, "output_tokens", None)
        return LLMResponse(
            text=text,
            model=resp.model,
            prompt_tokens=pt,
            completion_tokens=ct,
            total_tokens=(pt + ct) if pt is not None and ct is not None else None,
            finish_reason=resp.stop_reason,
            raw=resp,
        )


def generate(
    client: LLMClient,
    messages: list[Message],
    temperature: float = 0.1,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> LLMResponse:
    """Gera a resposta e recusa conteudo vazio, em vez de deixa-lo passar.

    Provider que devolve texto em branco nao respondeu: virava string vazia
    silenciosa e chegava na tela como bolha sem explicacao. Corte no teto de
    tokens nao e falha — o texto parcial sobe, e o `finish_reason` diz que ele
    esta incompleto (`is_truncated`).
    """
    resp = client.complete(messages=messages, temperature=temperature, max_tokens=max_tokens)
    if not resp.text.strip():
        raise GenerationError(
            f"O provider {client.name!r} ({resp.model or client.model}) "
            f"devolveu conteudo vazio (finish_reason={resp.finish_reason!r})."
        )
    return resp


def load_llm(
    provider: str | None = None,
    model: str | None = None,
) -> LLMClient:
    """Constroi um cliente LLM. Provider default vem de `LLM_PROVIDER` (ou 'groq')."""

    provider = (provider or os.environ.get("LLM_PROVIDER", "groq")).lower()

    if provider == "groq":
        # Import local: so importa o SDK quando o provider groq e usado.
        from groq import Groq

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY nao definida no ambiente.")
        model_name = model or os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
        # Vazio desliga: modelo que nao raciocina (llama, por ex.) recusa o parametro.
        effort = os.environ.get("GROQ_REASONING_EFFORT", REASONING_EFFORT_LOW).strip().lower()
        return GroqClient(
            model=model_name,
            reasoning_effort=effort or None,
            _client=Groq(api_key=api_key),
        )

    if provider in ("anthropic", "claude"):
        # Import local: so importa o SDK quando o provider anthropic e usado.
        import anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY nao definida no ambiente.")
        model_name = model or os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5")
        return AnthropicClient(model=model_name, _client=anthropic.Anthropic(api_key=api_key))

    raise ValueError(f"Provider LLM desconhecido: {provider!r}")
