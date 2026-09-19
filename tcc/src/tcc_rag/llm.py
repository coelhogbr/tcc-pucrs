"""Camada LLM plugavel.

Providers: Anthropic (Claude, default) e Groq, escolhidos via env
`LLM_PROVIDER`. O default e o Claude porque a politica do PhysioNet para uso do
MIMIC com servicos online sanciona a Anthropic nominalmente e nao menciona a
Groq — a escolha e de conformidade com a DUA, nao de custo ou qualidade. Trocar
de provider e mexer no `.env`; adicionar um e escrever outra implementacao da
Protocol `LLMClient`, sem nenhum caller mudar. Mensagens no formato
`role`/`content`. O que varia por modelo sai do ambiente: `ANTHROPIC_MODEL`,
`GROQ_MODEL` e `GROQ_REASONING_EFFORT`.

Aqui tambem mora o vocabulario de erro de cada provider: `is_truncated` traduz
o `finish_reason` para "o provider cortou no teto de tokens", `is_rate_limit`
reconhece o 429 transitorio, `RetryingLLMClient` o repete com espera crescente
e `generate` recusa conteudo vazio em vez de deixa-lo passar como resposta.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol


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

# Provider default: sancionado nominalmente pela politica do PhysioNet.
ANTHROPIC = "anthropic"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5"
DEFAULT_GROQ_MODEL = "llama-3.1-8b-instant"

# Limite de taxa estourado. Vale para os dois SDKs: `groq.RateLimitError` e
# `anthropic.RateLimitError` sao `APIStatusError` com `status_code = 429`.
RATE_LIMIT_STATUS = 429

# Repeticao do 429: tres tentativas, dobrando a espera (2 s, 4 s). Uma rajada de
# perguntas em sequencia cabe nisso; alem disso, esperar mais cansa mais do que
# refazer a pergunta.
RETRY_ATTEMPTS = 3
RETRY_BASE_DELAY = 2.0

# Os dois SDKs ja repetem 429 por conta propria, duas vezes, com backoff
# proprio. Somado ao envoltorio isso daria nove chamadas ao provider e uma
# espera que nenhum lugar documenta. A repeticao e do envoltorio, que e onde ela
# esta escrita, testada e medida — entao a do SDK fica desligada.
SDK_RETRIES = 0


class GenerationError(RuntimeError):
    """O provider respondeu, mas nao gerou resposta utilizavel."""


class ProviderConfigError(RuntimeError):
    """O provider selecionado nao esta configurado para rodar."""


class MissingAPIKeyError(ProviderConfigError):
    """O provider selecionado nao tem chave no ambiente."""


def is_truncated(finish_reason: str | None) -> bool:
    """Se o provider cortou a geracao no teto de tokens de saida.

    Truncagem de *geracao* — nao confundir com a de embedding, a de contexto
    nem com descarte de linha na montagem da resposta.
    """
    return (finish_reason or "").lower() in TRUNCATION_REASONS


def is_rate_limit(exc: BaseException) -> bool:
    """Se o erro do provider e um limite de taxa — transitorio, vale repetir.

    Olha o `status_code` do erro em vez da classe: e o que os dois SDKs expoem,
    e checar a classe exigiria importar o SDK aqui no topo, contra a invariante
    de que importar esta camada nao arrasta provider nenhum.
    """
    return getattr(exc, "status_code", None) == RATE_LIMIT_STATUS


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


@dataclass
class RetryingLLMClient:
    """Envoltorio que repete o limite de taxa, composto por fora do cliente.

    Implementa a mesma Protocol de quem envolve, entao entra no lugar dele e
    nenhum caller muda. Erro que nao e limite de taxa sobe na hora, sem
    repeticao — 401 e 400 nao melhoram por esperar. Esgotadas as tentativas, a
    falha sobe como `GenerationError`: quem recusou a chamada foi o provider, e
    e isso que a UI precisa dizer. Quem rotula o estagio e quem monta o payload;
    aqui nao se sabe nada sobre recuperacao.

    `sleep` entra por parametro para que os testes verifiquem a espera crescente
    sem dormir de verdade.
    """

    client: LLMClient
    attempts: int = RETRY_ATTEMPTS
    base_delay: float = RETRY_BASE_DELAY
    sleep: Callable[[float], None] = time.sleep

    @property
    def name(self) -> str:
        return self.client.name

    @property
    def model(self) -> str:
        return self.client.model

    def complete(
        self,
        messages: list[Message],
        temperature: float = 0.1,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> LLMResponse:
        for attempt in range(1, self.attempts + 1):
            try:
                return self.client.complete(
                    messages=messages, temperature=temperature, max_tokens=max_tokens
                )
            except Exception as exc:
                if not is_rate_limit(exc):
                    raise
                if attempt == self.attempts:
                    raise GenerationError(
                        f"O provider {self.name!r} ({self.model}) recusou a chamada "
                        f"por limite de taxa em {self.attempts} tentativas. Tente de "
                        f"novo em alguns instantes."
                    ) from exc
                self.sleep(self.base_delay * 2 ** (attempt - 1))
        raise ValueError(f"attempts precisa ser >= 1, recebeu {self.attempts!r}.")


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


def load_llm(provider: str | None = None, model: str | None = None) -> LLMClient:
    """Constroi o cliente LLM do ambiente, ja com repeticao de limite de taxa.

    Provider default vem de `LLM_PROVIDER`, e na falta dele e o Anthropic — a
    politica do PhysioNet sanciona a Claude nominalmente para texto do MIMIC. A
    Groq continua selecionavel, e enquanto `ANTHROPIC_API_KEY` nao existir e com
    ela que o sistema roda: basta `LLM_PROVIDER=groq` no `.env`.

    O envoltorio de repeticao e montado aqui, e nao em cada caller, porque e
    aqui que todo mundo pega o cliente.
    """

    provider = (provider or os.environ.get("LLM_PROVIDER", ANTHROPIC)).strip().lower()

    if provider in (ANTHROPIC, "claude"):
        api_key = _require_api_key("ANTHROPIC_API_KEY", provider)
        # Import local: so importa o SDK quando o provider anthropic e usado.
        import anthropic

        model_name = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
        client: LLMClient = AnthropicClient(
            model=model_name,
            _client=anthropic.Anthropic(api_key=api_key, max_retries=SDK_RETRIES),
        )
    elif provider == "groq":
        api_key = _require_api_key("GROQ_API_KEY", provider)
        # Import local: so importa o SDK quando o provider groq e usado.
        from groq import Groq

        model_name = model or os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        # Vazio desliga: modelo que nao raciocina (llama, por ex.) recusa o parametro.
        effort = os.environ.get("GROQ_REASONING_EFFORT", REASONING_EFFORT_LOW).strip().lower()
        client = GroqClient(
            model=model_name,
            reasoning_effort=effort or None,
            _client=Groq(api_key=api_key, max_retries=SDK_RETRIES),
        )
    else:
        raise ProviderConfigError(
            f"Provider LLM desconhecido: {provider!r}. "
            f"Valores aceitos em LLM_PROVIDER: 'anthropic' (default) ou 'groq'."
        )

    return RetryingLLMClient(client=client)


def _require_api_key(variable: str, provider: str) -> str:
    """Devolve a chave do provider, ou diz o que configurar — nunca um traceback."""
    api_key = (os.environ.get(variable) or "").strip()
    if not api_key:
        raise MissingAPIKeyError(
            f"O provider {provider!r} esta selecionado e {variable} esta vazia no "
            f"ambiente. Preencha {variable} no .env, ou selecione outro provider "
            f"com LLM_PROVIDER (aceita 'anthropic' ou 'groq')."
        )
    return api_key
