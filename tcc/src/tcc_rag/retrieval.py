"""Funcoes de retrieval reutilizaveis (vector search).

Usada pelo CLI de query, pelo pipeline RAG e pela avaliacao. O `Embedder` e
injetado (nao construido aqui) e o resultado vem tipado como `RetrievedChunk`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pymongo.collection import Collection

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
    k: int = 5,
    section: str | None = None,
    embedding_model: str | None = None,
    num_candidates: int = 100,
    index_name: str = "notes_vector_index",
) -> list[RetrievedChunk]:
    """Embeda a query e roda $vectorSearch contra a colecao `notes`.

    `section` e `embedding_model` sao filtros opcionais que empilham no
    $vectorSearch. `num_candidates` e o pool ANN antes do ranking.
    """
    qvec = embedder.encode([query])[0].tolist()

    vector_stage: dict[str, Any] = {
        "$vectorSearch": {
            "index": index_name,
            "path": "embedding",
            "queryVector": qvec,
            "numCandidates": num_candidates,
            "limit": k,
        }
    }

    filters: dict[str, Any] = {}
    if section:
        filters["section"] = section
    if embedding_model:
        filters["embedding_model"] = embedding_model
    if filters:
        vector_stage["$vectorSearch"]["filter"] = filters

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
