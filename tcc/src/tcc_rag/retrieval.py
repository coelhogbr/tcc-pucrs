"""Funcoes de retrieval reutilizaveis (vector search).

Usada pelo CLI de query, pelo pipeline RAG e pela avaliacao. O `Embedder` e
injetado (nao construido aqui) e o resultado vem tipado como `RetrievedChunk`.
Campo de vetor e indice vem do braco (`tcc_rag.arms`): este modulo nao sabe
onde nenhum vetor mora.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any

from pymongo.collection import Collection

from tcc_rag.arms import Arm, filter_paths
from tcc_rag.embeddings import Embedder


@dataclass
class RetrievedChunk:
    """Resultado tipado de uma chamada de retrieval."""

    note_id: str
    subject_id: int | str
    section: str
    section_order: int
    text: str
    char_count: int
    score: float

    @property
    def citation(self) -> str:
        return f"{self.note_id}#{self.section}"


def vector_search_stage(
    arm: Arm,
    qvec: list[float],
    k: int,
    num_candidates: int,
    section: str | None = None,
    note_ids: Sequence[str] | None = None,
    exact: bool = False,
) -> dict[str, Any]:
    """O estagio $vectorSearch no campo e no indice do braco.

    `exact` troca o ANN pela busca exata (ENN): sem pool de candidatos, o
    resultado deixa de depender do grafo HNSW com que o indice foi montado.

    O recorte de notas vai como filtro *dentro* da busca, nao como pos-filtro:
    o pool ANN e sorteado so entre essas notas, como era quando o acervo so
    tinha elas. Por isso o indice do braco precisa declarar `note_id` como
    filtro; o legado nao declara.
    """
    clauses: list[dict[str, Any]] = []
    if section:
        clauses.append({"section": section})
    if note_ids is not None:
        if not note_ids:
            raise ValueError("Recorte sem nenhuma nota: a busca nao devolveria vizinho algum.")
        if "note_id" not in filter_paths(arm):
            raise ValueError(
                f"O indice {arm.index!r} do braco {arm.name!r} nao declara `note_id` como filtro."
            )
        clauses.append({"note_id": {"$in": list(note_ids)}})

    stage: dict[str, Any] = {
        "index": arm.index,
        "path": arm.field,
        "queryVector": qvec,
        "limit": k,
    }
    if exact:
        stage["exact"] = True
    else:
        stage["numCandidates"] = num_candidates
    if len(clauses) == 1:
        stage["filter"] = clauses[0]
    elif clauses:
        stage["filter"] = {"$and": clauses}
    return {"$vectorSearch": stage}


def retrieve(
    coll: Collection,
    query: str,
    embedder: Embedder,
    arm: Arm,
    k: int = 5,
    section: str | None = None,
    num_candidates: int = 100,
    note_ids: Sequence[str] | None = None,
    exact: bool = False,
) -> list[RetrievedChunk]:
    """Embeda a query e roda $vectorSearch no campo e no indice do braco.

    `embedder` precisa ser o do mesmo braco: um vetor de outro modelo com a
    mesma dimensao nao da erro, da vizinhos sem sentido. `section` e filtro
    opcional no $vectorSearch; `num_candidates` e o pool ANN antes do ranking;
    `note_ids` restringe a busca a essas notas (o recorte de 1k); `exact`
    troca o ANN pela busca exata.
    """
    if embedder.dim != arm.dim:
        raise ValueError(
            f"Embedder de {embedder.dim} dimensoes contra o braco {arm.name!r}, de {arm.dim}."
        )
    qvec = embedder.encode([query])[0].tolist()

    pipeline = [
        vector_search_stage(
            arm,
            qvec,
            k=k,
            num_candidates=num_candidates,
            section=section,
            note_ids=note_ids,
            exact=exact,
        ),
        {
            "$project": {
                "_id": 0,
                "note_id": 1,
                "subject_id": 1,
                "section": 1,
                "section_order": 1,
                "text": 1,
                "char_count": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]

    return [
        RetrievedChunk(
            note_id=doc["note_id"],
            subject_id=doc["subject_id"],
            section=doc["section"],
            section_order=doc["section_order"],
            text=doc["text"],
            char_count=doc["char_count"],
            score=doc["score"],
        )
        for doc in coll.aggregate(pipeline)
    ]
