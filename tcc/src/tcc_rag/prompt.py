"""Template de prompt para RAG clinico sobre discharge notes do MIMIC-IV.

Instrucoes em ingles (o contexto recuperado esta em ingles); o idioma da
resposta final e controlado por `answer_language`. O prompt de sistema exige
resposta so com base no contexto, admissao de contexto insuficiente e trato dos
marcadores de anonimizacao como desconhecido — em qualquer estilo. A citacao
`[note_id#section]` e a unica regra que varia: ela so e emitida no estilo que
pede citacao (`tcc_rag.style`), para que nenhuma mensagem mande citar e proiba
citar ao mesmo tempo.
"""

from __future__ import annotations

from tcc_rag.llm import Message
from tcc_rag.retrieval import RetrievedChunk
from tcc_rag.style import CLINICAL, cites


PREAMBLE = """You are a clinical research assistant analyzing de-identified \
discharge summaries from the MIMIC-IV dataset."""

CONTEXT_ONLY_RULE = (
    "Answer ONLY based on the provided context excerpts. Do not use outside medical knowledge."
)
INSUFFICIENT_RULE = "If the context is insufficient to answer, say so explicitly. Do not speculate."
CITATION_RULE = (
    "Cite every clinical claim with the source tag in square brackets, "
    "e.g. [10029484-DS-12#Discharge Diagnosis]."
)
DEID_RULE = (
    "The notes contain `___` placeholders where PHI (names, dates, locations) was removed "
    "for de-identification. Treat these as unknown, never as missing data to fill in."
)
CONCISE_RULE = "Be concise. Prefer bullet points for lists of findings or diagnoses."


def build_system_prompt(style: str = CLINICAL) -> str:
    """Monta o prompt de sistema com as regras que valem para o estilo pedido.

    A regra de citacao entra so quando o estilo cita; as demais valem sempre. A
    numeracao acompanha as regras emitidas, sem buraco onde a citacao nao entrou.
    """
    rules = [CONTEXT_ONLY_RULE, INSUFFICIENT_RULE]
    if cites(style):
        rules.append(CITATION_RULE)
    rules += [DEID_RULE, CONCISE_RULE]
    numbered = "\n".join(f"{n}. {rule}" for n, rule in enumerate(rules, 1))
    return f"{PREAMBLE}\n\nRules you MUST follow:\n{numbered}\n"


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
    style: str = CLINICAL,
) -> list[Message]:
    """Monta as mensagens no formato OpenAI/Groq chat.

    O estilo atravessa as duas mensagens: style="plain" pede resposta em
    linguagem leiga e proibe a tag no texto — e por isso o prompt de sistema
    tambem sai sem a regra de citacao; "clinical" mantem o tom tecnico e a
    citacao, pedida nos dois lados na mesma direcao.
    """
    context = format_context(chunks) if chunks else "(no relevant excerpts found)"

    lang_hint = {
        "en": "Answer in English.",
        "pt": "Responda em portugues do Brasil.",
    }.get(answer_language, "Answer in English.")

    if cites(style):
        style_hint = "Use the citation format [note_id#section] for every clinical claim."
    else:
        style_hint = (
            "Explain in plain, everyday language for a non-specialist reader. Avoid medical "
            "jargon; if a technical term is unavoidable, add a short parenthesis explaining it. "
            "Write a short flowing summary; if you list items, put each on one line starting with "
            "'- ' as 'Label: explanation'. Do NOT use headings, markdown (**, ##) or tables. "
            "Do NOT include bracket citation tags in the text (the sources are shown separately). "
            "Still answer ONLY from the context and say plainly if it is insufficient."
        )

    user = (
        f"Question: {query}\n\n"
        f"Context excerpts (top {len(chunks)} matches from vector search):\n\n"
        f"{context}\n\n"
        f"{lang_hint} {style_hint}"
    )

    return [
        {"role": "system", "content": build_system_prompt(style)},
        {"role": "user", "content": user},
    ]
