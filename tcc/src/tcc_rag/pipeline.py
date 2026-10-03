"""O contexto de uma pergunta, como a API o monta: modo caso ou seções soltas.

A API (`scripts/serve_api.py`) e a avaliação da resposta (`scripts/answer_eval.py`)
precisam do mesmo contexto para a mesma pergunta — avaliar uma resposta montada
de outro jeito mediria outro sistema. Por isso a decisão do modo e as duas
buscas moram aqui, e os dois chamam `retrieve_context`.

No modo caso a busca acha a nota com `choose_case_note` e o contexto são as
seções narrativas dela; se o modo caso não acha seção, ou a pergunta não é de
caso, o contexto são os vizinhos mantidos pela política de recuperação.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pymongo.collection import Collection

from tcc_rag.answer import choose_case_note
from tcc_rag.arms import Arm
from tcc_rag.embeddings import Embedder
from tcc_rag.policy import RetrievalPolicy
from tcc_rag.retrieval import RetrievedChunk, search

# Seções narrativas de uma nota, em ordem de leitura (usadas no modo "caso").
CASE_SECTIONS = (
    "Chief Complaint",
    "History of Present Illness",
    "Brief Hospital Course",
    "Pertinent Results",
    "Discharge Diagnosis",
)
MAX_SEC_CHARS = 2000  # corta seções longas (ex: Brief Hospital Course) no contexto

# Os vizinhos entre os quais o modo caso escolhe a nota.
CASE_K = 10

CASE = "case"
CHUNKS = "chunks"
CASE_CHOICES: tuple[str, ...] = ("auto", "always", "off")

# Perguntas do tipo "me fale sobre um paciente / caso" -> modo caso.
_CASE_RE = re.compile(r"\b(patient|paciente|case|caso)\b|tell me about|fale sobre|descrev|resum|hist[óo]ria", re.I)


@dataclass(frozen=True)
class Context:
    """O que vai ao prompt (`chunks`), os vizinhos da busca que o produziu e o modo."""

    mode: str
    chunks: list[RetrievedChunk]
    candidates: list[RetrievedChunk]


def wants_case(question: str, case: str = "auto") -> bool:
    """Se a pergunta vai ao modo caso: `auto` detecta pela pergunta; `always`/`off` forçam."""
    if case == "always":
        return True
    if case == "off":
        return False
    return bool(_CASE_RE.search(question))


def retrieve_case(
    coll: Collection,
    embedder: Embedder,
    arm: Arm,
    policy: RetrievalPolicy,
    question: str,
    search_query: str,
    num_candidates: int,
) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
    """Acha o melhor paciente e devolve as seções narrativas só daquela nota.

    Devolve também os vizinhos — os dez vizinhos que a busca vetorial
    considerou antes da escolha, mais as cópias que o colapso tirou deles.
    Eles não vão ao prompt, mas sobem ao painel: sem os descartados a
    escolha da nota é invisível.
    """
    found = search(
        coll=coll,
        query=search_query,
        embedder=embedder,
        arm=arm,
        k=CASE_K,
        policy=policy,
        num_candidates=num_candidates,
        question=question,
    )
    # A nota sai dos mantidos: uma cópia não pode ganhar a escolha pelo mesmo texto.
    best = choose_case_note(found.kept)
    if best is None:
        return [], found.neighbors
    note_id, score = best.note_id, best.score
    docs = list(
        coll.find(
            {"note_id": note_id, "section": {"$in": list(CASE_SECTIONS)}},
            projection={"_id": 0, "note_id": 1, "subject_id": 1, "section": 1,
                        "section_order": 1, "text": 1},
        ).sort("section_order", 1)
    )
    chunks = []
    for d in docs:
        text = d["text"].strip()[:MAX_SEC_CHARS]
        chunks.append(
            RetrievedChunk(
                note_id=d["note_id"],
                subject_id=d.get("subject_id", ""),
                section=d["section"],
                section_order=d["section_order"],
                text=text,
                char_count=len(text),
                score=score,
            )
        )
    return chunks, found.neighbors


def retrieve_context(
    coll: Collection,
    embedder: Embedder,
    arm: Arm,
    policy: RetrievalPolicy,
    question: str,
    search_query: str,
    k: int,
    num_candidates: int,
    case: str = "auto",
) -> Context:
    """O contexto da pergunta: o modo caso quando ele vale e acha seções; senão, seções soltas."""
    if wants_case(question, case):
        chunks, candidates = retrieve_case(coll, embedder, arm, policy, question, search_query, num_candidates)
        if chunks:
            return Context(CASE, chunks, candidates)
    found = search(
        coll=coll,
        query=search_query,
        embedder=embedder,
        arm=arm,
        k=k,
        policy=policy,
        num_candidates=num_candidates,
        question=question,
    )
    # Fora do modo caso não há escolha de nota: todo vizinho mantido entra no
    # contexto, e só as cópias colapsadas sobem descartadas. Os vizinhos do modo
    # caso, se houve tentativa, ficam para trás de propósito: o painel audita a
    # busca que produziu o contexto, e misturar duas buscas numa lista só daria
    # um ranking que nunca existiu.
    return Context(CHUNKS, found.kept, found.neighbors)
