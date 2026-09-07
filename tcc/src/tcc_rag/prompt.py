"""Template de prompt para RAG clinico sobre discharge notes do MIMIC-IV.

Instrucoes em ingles (o contexto recuperado esta em ingles); o idioma da
resposta final e controlado por `answer_language`. O system prompt exige
resposta so com base no contexto, admissao de contexto insuficiente e citacao
das fontes no formato `[note_id#section]`.
"""

from __future__ import annotations

from tcc_rag.llm import Message
from tcc_rag.retrieval import RetrievedChunk


SYSTEM_PROMPT = """You are a clinical research assistant analyzing de-identified \
discharge summaries from the MIMIC-IV dataset.

Rules you MUST follow:
1. Answer ONLY based on the provided context excerpts. Do not use outside medical knowledge.
2. If the context is insufficient to answer, say so explicitly. Do not speculate.
3. Cite every clinical claim with the source tag in square brackets, e.g. [10029484-DS-12#Discharge Diagnosis].
4. The notes contain `___` placeholders where PHI (names, dates, locations) was \
removed for de-identification. Treat these as unknown, never as missing data to fill in.
5. Be concise. Prefer bullet points for lists of findings or diagnoses.
"""


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Monta o bloco de contexto numerado pro user message."""
    blocks = []
    for i, ch in enumerate(chunks, 1):
        header = (
            f"[#{i}] source={ch.note_id}#{ch.section} "
            f"(subject={ch.subject_id}, score={ch.score:.3f})"
        )
        blocks.append(f"{header}\n{ch.text.strip()}")
    return "\n\n---\n\n".join(blocks)


def build_messages(
    query: str,
    chunks: list[RetrievedChunk],
    answer_language: str = "en",
) -> list[Message]:
    """Monta as mensagens no formato OpenAI/Groq chat."""
    context = format_context(chunks) if chunks else "(no relevant excerpts found)"

    lang_hint = {
        "en": "Answer in English.",
        "pt": "Responda em portugues do Brasil.",
    }.get(answer_language, "Answer in English.")

    user = (
        f"Question: {query}\n\n"
        f"Context excerpts (top {len(chunks)} matches from vector search):\n\n"
        f"{context}\n\n"
        f"{lang_hint} Use the citation format [note_id#section] for every clinical claim."
    )

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
