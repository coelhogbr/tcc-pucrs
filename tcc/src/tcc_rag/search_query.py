"""Consulta de busca: o texto que vai ao embedder, separado da pergunta.

No bge-m3 o enquadramento "um paciente com" fica perto de qualquer seção que
comece por "Patient…", e o português leigo não chega ao termo clínico. Por isso
o embedder recebe a pergunta reescrita pelo LLM como frase clínica curta em
inglês (ADR-0005). A pergunta continua indo ao prompt e continua sendo o que a
regra de Family History lê (`tcc_rag.policy.asks_about_family`).

Módulo puro: sem Mongo, sem torch.
"""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

from tcc_rag.llm import LLMClient, generate

# O enquadramento das perguntas da interface: o pedido, o artigo, o sujeito e a
# ligação até a condição. Cada palavra pede fronteira de palavra e espaço depois,
# para que o "a" de "apendicite" não saia como artigo.
_FRAME = re.compile(
    r"^\s*"
    r"(?:(?:me\s+fale\s+sobre|fale\s+sobre|me\s+conte\s+sobre|descreva|resuma"
    r"|tell\s+me\s+about|describe)\s+)?"
    r"(?:(?:um|uma|o|a|os|as|an|the)\s+)?"
    r"(?:paciente|pacientes|patient|patients|caso|case)\b\s*"
    r"(?:(?:com|que\s+teve|que\s+tem|que\s+sofreu|with|who\s+had|who\s+has)\s+)?"
    r"(?:(?:um|uma|an|a)\s+)?",
    re.IGNORECASE,
)


def strip_frame(question: str) -> str:
    """A pergunta sem o enquadramento nem a pontuação final; a pergunta inteira
    quando não sobra nada."""
    stripped = _FRAME.sub("", question, count=1).strip(" .?!")
    return stripped or question


# De onde veio a consulta de busca: a reescrita do LLM, o recuo sem
# enquadramento quando a reescrita falhou, ou a própria pergunta com a
# reescrita desligada.
REWRITE = "rewrite"
FALLBACK = "fallback"
OFF = "off"

# O interruptor: eixo próprio, fora da política de recuperação. `--query-rewrite`
# na linha de comando prevalece sobre `QUERY_REWRITE` no `.env`, como o `--arm`
# sobre `EMBEDDING_ARM`.
QUERY_REWRITE_ENV = "QUERY_REWRITE"
QUERY_REWRITE_STATES: tuple[str, ...] = ("on", "off")
DEFAULT_QUERY_REWRITE = "on"

# A instrução do protótipo (`.scratch/nota-do-caso/prototipo.py`), a que mediu 17 de 22.
REWRITE_INSTRUCTION = (
    "Rewrite the user's question as a short English clinical search phrase naming the "
    "condition, in the terminology a US discharge summary would use. Reply with the phrase only."
)

# Uma frase curta; a folga cobre o raciocínio dos modelos que raciocinam.
REWRITE_MAX_TOKENS = 256


@dataclass(frozen=True)
class SearchQuery:
    """O texto que vai ao embedder e de onde ele veio."""

    text: str
    source: str


def build_search_query(question: str, llm: LLMClient | None, enabled: bool = True) -> SearchQuery:
    """A consulta de busca da pergunta: a reescrita do LLM, ou o recuo; com a
    reescrita desligada, a própria pergunta, sem chamar o LLM.

    Só a pergunta vai ao provider, nenhum texto do MIMIC. Qualquer falha da
    reescrita — erro do provider, resposta vazia — vira o recuo, a pergunta sem
    o enquadramento: a falha da reescrita nunca vira falha de recuperação.
    """
    if not enabled:
        return SearchQuery(question, OFF)
    messages = [
        {"role": "system", "content": REWRITE_INSTRUCTION},
        {"role": "user", "content": question},
    ]
    try:
        text = generate(llm, messages, max_tokens=REWRITE_MAX_TOKENS).text.strip().strip('"').strip()
    except Exception:  # noqa: BLE001 — o recuo existe justamente para qualquer falha
        text = ""
    if not text:
        return SearchQuery(strip_frame(question), FALLBACK)
    return SearchQuery(text, REWRITE)


def resolve_query_rewrite(cli: str | None, environ: Mapping[str, str] = os.environ) -> str:
    """O estado pedido na linha de comando; senão o da configuração; senão `on`."""
    state = (cli or environ.get(QUERY_REWRITE_ENV) or DEFAULT_QUERY_REWRITE).strip().lower()
    if state not in QUERY_REWRITE_STATES:
        raise ValueError(
            f"{QUERY_REWRITE_ENV}={state!r}; aceitos: {', '.join(QUERY_REWRITE_STATES)}."
        )
    return state


def add_query_rewrite_argument(parser: argparse.ArgumentParser) -> None:
    """O `--query-rewrite` dos CLIs. Default `None`: `resolve_query_rewrite`
    decide depois do `load_dotenv`, para que `QUERY_REWRITE` do `.env` valha."""
    parser.add_argument(
        "--query-rewrite",
        choices=list(QUERY_REWRITE_STATES),
        default=None,
        help=f"Reescrita da consulta de busca pelo LLM (default: ${QUERY_REWRITE_ENV} ou "
        f"'{DEFAULT_QUERY_REWRITE}').",
    )
