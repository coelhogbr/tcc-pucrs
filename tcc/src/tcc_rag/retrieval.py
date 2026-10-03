"""Funcoes de retrieval reutilizaveis (vector search).

Usada pelo CLI de query, pelo pipeline RAG e pela avaliacao. O `Embedder` e
injetado (nao construido aqui) e o resultado vem tipado como `RetrievedChunk`.
Campo de vetor e indice vem do braco (`tcc_rag.arms`): este modulo nao sabe
onde nenhum vetor mora. `search` aplica a politica de recuperacao
(`tcc_rag.policy`) sobre o `retrieve`.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
from typing import Any

from pymongo.collection import Collection

from tcc_rag.arms import Arm
from tcc_rag.embeddings import Embedder
from tcc_rag.policy import (
    DEFAULT_POLICY,
    RetrievalPolicy,
    collapse_repeats,
    excluded_sections,
    search_limit,
    searches_family_history,
)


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
    exclude_sections: Sequence[str] = (),
) -> dict[str, Any]:
    """O estagio $vectorSearch no campo e no indice do braco.

    `exact` troca o ANN pela busca exata (ENN): sem pool de candidatos, o
    resultado deixa de depender do grafo HNSW com que o indice foi montado.

    O recorte de notas vai como filtro *dentro* da busca, nao como pos-filtro:
    o pool ANN e sorteado so entre essas notas, como era quando o acervo so
    tinha elas. Todo indice declara `note_id` como filtro
    (`tcc_rag.arms.vector_index_definition`).

    `exclude_sections` tambem vai dentro da busca: as vagas das secoes
    excluidas sao preenchidas pelos proximos vizinhos, o que um pos-filtro nao
    faria. `section` ja e campo de filtro de todo indice.
    """
    clauses: list[dict[str, Any]] = []
    if section:
        clauses.append({"section": section})
    if note_ids is not None:
        if not note_ids:
            raise ValueError("Recorte sem nenhuma nota: a busca nao devolveria vizinho algum.")
        clauses.append({"note_id": {"$in": list(note_ids)}})
    if exclude_sections:
        clauses.append({"section": {"$nin": list(exclude_sections)}})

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
    exclude_sections: Sequence[str] = (),
) -> list[RetrievedChunk]:
    """Embeda a query e roda $vectorSearch no campo e no indice do braco.

    `embedder` precisa ser o do mesmo braco: um vetor de outro modelo com a
    mesma dimensao nao da erro, da vizinhos sem sentido. `section` e filtro
    opcional no $vectorSearch; `num_candidates` e o pool ANN antes do ranking;
    `note_ids` restringe a busca a essas notas (o recorte de 1k); `exact`
    troca o ANN pela busca exata; `exclude_sections` tira essas secoes da
    busca.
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
            exclude_sections=exclude_sections,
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


@dataclass
class Retrieval:
    """O que a busca com politica devolve.

    `kept` sao ate K vizinhos distintos; `collapsed`, as copias que o colapso
    tirou do caminho; `neighbors`, todos os que a busca olhou, na ordem do
    ranking — mantidos e colapsados intercalados como vieram;
    `family_history`, se Family History entrou na busca.
    """

    kept: list[RetrievedChunk]
    collapsed: list[RetrievedChunk]
    neighbors: list[RetrievedChunk]
    family_history: bool = True


def search(
    coll: Collection,
    query: str,
    embedder: Embedder,
    arm: Arm,
    k: int = 5,
    policy: RetrievalPolicy = DEFAULT_POLICY,
    num_candidates: int = 100,
    note_ids: Sequence[str] | None = None,
    exact: bool = False,
    question: str | None = None,
) -> Retrieval:
    """`retrieve` com a politica de recuperacao aplicada.

    `query` e a consulta de busca, o que vai ao embedder; `question` e a
    pergunta do usuario, o que a regra de Family History le
    (`tcc_rag.search_query`). Sem `question`, as duas sao a mesma.

    Com colapso, pede `search_limit` vizinhos (3 x K, limitado ao pool ANN) e
    fica com os K primeiros distintos; se o acervo nao tiver K distintos,
    devolve os que houver, sem completar com copias. A regra de Family History
    da politica decide, pela pergunta, se a secao sai da busca.
    """
    if question is None:
        question = query
    limit = search_limit(k, policy, None if exact else num_candidates)
    family_history = searches_family_history(policy, question)
    found = retrieve(
        coll=coll,
        query=query,
        embedder=embedder,
        arm=arm,
        k=limit,
        num_candidates=num_candidates,
        note_ids=note_ids,
        exact=exact,
        exclude_sections=excluded_sections(policy, question),
    )
    if not policy.collapse:
        return Retrieval(kept=found, collapsed=[], neighbors=found, family_history=family_history)
    kept, collapsed = collapse_repeats(found, k=k)
    # O colapso varre o ranking do topo e para no K-esimo mantido: o que ele
    # olhou e um prefixo do que a busca devolveu.
    return Retrieval(
        kept=kept,
        collapsed=collapsed,
        neighbors=found[: len(kept) + len(collapsed)],
        family_history=family_history,
    )


def count_searchable(coll: Collection, arm: Arm, note_ids: Sequence[str] | None = None) -> dict[str, int]:
    """O que a busca do braço enxerga: seções e notas com vetor no campo dele,
    dentro do recorte. Vai à procedência de todo arquivo de resultado — um campo
    vazio, um recorte que não casa com o acervo ou um acervo que mudou aparecem
    aqui, e não como métrica baixa."""
    match: dict[str, Any] = {arm.field: {"$exists": True}}
    if note_ids is not None:
        match["note_id"] = {"$in": list(note_ids)}
    return {
        "sections": coll.count_documents(match),
        "notes": len(coll.distinct("note_id", match)),
    }
