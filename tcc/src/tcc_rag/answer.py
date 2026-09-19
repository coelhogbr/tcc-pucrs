"""Montagem da resposta: do texto do modelo ao payload que o front consome.

Funções puras, no mesmo contrato do módulo de avaliação: não conhecem Mongo,
HTTP nem o SDK de nenhum provider. O servidor HTTP recupera, chama o LLM e
delega tudo o que é transformação de resposta para cá.

Três responsabilidades:

- montar o payload (`build_answer`, `no_results_answer`);
- separar o texto do modelo em abertura, bullets e encerramento
  (`split_answer`), tirando markdown e citação — hoje a linha que contém uma
  tag `[note_id#section]` é descartada inteira, comportamento preservado aqui
  tal como estava;
- escolher a nota que ancora a resposta no modo caso (`choose_case_note`).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # evita puxar pymongo (via retrieval) para dentro do módulo puro
    from tcc_rag.retrieval import RetrievedChunk

# Seções que caracterizam o caso ATUAL (evita escolher a nota por Family/Past History).
PRIMARY_SECTIONS = (
    "Discharge Diagnosis",
    "History of Present Illness",
    "Brief Hospital Course",
    "Chief Complaint",
)
# Margem de score dentro da qual o Discharge Diagnosis ganha do melhor colocado.
DX_SCORE_MARGIN = 0.03

MAX_SNIPPET_CHARS = 240  # recorte do trecho mostrado no painel de fontes

_CITE_INLINE = re.compile(r"\s*\[[^\]]*\d{3,}-[A-Za-z]{1,4}-\d+[^\]]*\]")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_NOTE_ID = re.compile(r"\d{3,}-[A-Za-z]{1,4}-\d+")


def clean_md(s: str) -> str:
    s = _CITE_INLINE.sub("", s)              # tira citações [note_id#section] inline
    s = re.sub(r"^#{1,6}\s*", "", s)          # tira marcador de título markdown
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    return s.replace("`", "").strip()


def _is_citation_line(line: str) -> bool:
    """Linha que é tag de citação / cabeçalho de fontes (o painel já mostra isso)."""
    s = line.strip().lower()
    return bool(_NOTE_ID.search(s)) or s.startswith(
        ("fonte", "source", "referê", "refere", "---", "===", "citaç", "citac")
    )


def split_answer(text: str) -> dict:
    """Separa a resposta do LLM em abertura + bullets (markdown) + encerramento.

    Faz o texto render bem na UI; se não houver bullets, tudo vai em `text`.
    Descarta linhas de citação/fontes (mostradas à parte no painel de fontes).
    """
    opening: list[str] = []
    bullets: list[dict] = []
    closing: list[str] = []
    stage = "open"
    for line in text.strip().splitlines():
        if _is_citation_line(line):
            continue
        m = _BULLET.match(line)
        if m:
            stage = "bullets"
            item = clean_md(m.group(1))
            head, sep, rest = item.partition(": ")
            if sep and len(head) <= 40:
                bullets.append({"label": head, "text": rest.strip()})
            else:
                bullets.append({"label": "", "text": item})
        elif line.strip():
            (opening if stage == "open" else closing).append(clean_md(line))
            if stage == "bullets":
                stage = "closing"
    text_out = " ".join(opening)
    if not text_out and not bullets:  # resposta sem estrutura -> tudo em text
        text_out = clean_md(text.strip())
    return {
        "text": text_out,
        "bullets": bullets,
        "closing": " ".join(closing),
    }


def chunk_to_source(ch: RetrievedChunk) -> dict:
    return {
        "title": f"{ch.section} — {ch.note_id}",
        "meta": f"MIMIC-IV discharge • {ch.section} • score {ch.score:.3f}",
        "url": "#",
        "snippet": ch.text.strip().replace("\n", " ")[:MAX_SNIPPET_CHARS],
    }


def build_answer(model_text: str, chunks: list[RetrievedChunk]) -> dict:
    """Payload da resposta: texto do modelo estruturado + as seções que o alimentaram."""
    out = split_answer(model_text)
    out["sources"] = [chunk_to_source(ch) for ch in chunks]
    return out


def no_results_answer() -> dict:
    """Payload de quando a recuperação não devolveu nenhuma seção."""
    return {
        "text": "Nenhum trecho relevante foi recuperado no índice para essa consulta.",
        "bullets": [],
        "sources": [],
    }


def choose_case_note(candidates: list[RetrievedChunk]) -> RetrievedChunk | None:
    """Escolhe, entre os vizinhos, a seção cuja nota ancora a resposta no modo caso.

    Prefere ancorar no Discharge Diagnosis (o "veredito" da internação) quando
    ele estiver a menos de `DX_SCORE_MARGIN` do melhor score — evita nota onde o
    termo é só menção de passagem (ex: "diabetes" no histórico). Devolve o
    candidato vencedor (o chamador usa `note_id` e `score`), ou None se não
    houver candidato.
    """
    if not candidates:
        return None
    best = next((c for c in candidates if c.section in PRIMARY_SECTIONS), candidates[0])
    dx = next(
        (
            c
            for c in candidates
            if c.section == "Discharge Diagnosis" and c.score >= best.score - DX_SCORE_MARGIN
        ),
        None,
    )
    return dx or best
