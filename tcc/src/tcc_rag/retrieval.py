"""Funcoes de retrieval reutilizaveis (vector search).

Usada pelo CLI de query, pelo pipeline RAG e pela avaliacao. O `Embedder` e
injetado (nao construido aqui) e o resultado vem tipado como `RetrievedChunk`.
Campo de vetor e indice vem do braco (`tcc_rag.arms`): este modulo nao sabe
onde nenhum vetor mora.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pymongo.collection import Collection

from tcc_rag.arms import Arm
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


def retrieve(
    coll: Collection,
    query: str,
    embedder: Embedder,
    arm: Arm,
    k: int = 5,
    section: str | None = None,
    num_candidates: int = 100,
) -> list[RetrievedChunk]:
    """Embeda a query e roda $vectorSearch no campo e no indice do braco.

    `embedder` precisa ser o do mesmo braco: um vetor de outro modelo com a
    mesma dimensao nao da erro, da vizinhos sem sentido. `section` e filtro
    opcional no $vectorSearch; `num_candidates` e o pool ANN antes do ranking.
    """
    if embedder.dim != arm.dim:
        raise ValueError(
            f"Embedder de {embedder.dim} dimensoes contra o braco {arm.name!r}, de {arm.dim}."
        )
    qvec = embedder.encode([query])[0].tolist()

    vector_stage: dict[str, Any] = {
        "$vectorSearch": {
            "index": arm.index,
            "path": arm.field,
            "queryVector": qvec,
            "numCandidates": num_candidates,
            "limit": k,
        }
    }

    if section:
        vector_stage["$vectorSearch"]["filter"] = {"section": section}

    pipeline = [
        vector_stage,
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
