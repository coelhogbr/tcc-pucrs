"""Metricas de avaliacao de recuperacao: Recall@K e MRR.

Funcoes puras: recebem listas de note_ids recuperados e o conjunto-gabarito,
sem conhecer Mongo nem embeddings. A relevancia e no nivel da nota, entao os
chunks recuperados sao colapsados em notas unicas (ordem de primeira aparicao)
antes de medir.

    Recall@K = |relevantes ∩ top-K notas| / |relevantes|
    RR       = 1 / rank da primeira nota relevante  (0 se nenhuma no pool)
    MRR      = media dos RR sobre todas as consultas
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean


def dedupe_preserving_order(note_ids: list[str]) -> list[str]:
    """Colapsa note_ids (nivel chunk) em notas unicas; 1a aparicao define o rank.

    Ex.: [A, A, B, A, C] -> [A, B, C] (ranks 1, 2, 3).
    """
    seen: set[str] = set()
    ordered: list[str] = []
    for nid in note_ids:
        if nid not in seen:
            seen.add(nid)
            ordered.append(nid)
    return ordered


def recall_at_k(ranked_notes: list[str], relevant: set[str], k: int) -> float:
    """Fracao das notas relevantes entre as top-K. Com 1 relevante = Hit@K."""
    if not relevant:
        return 0.0
    topk = set(ranked_notes[:k])
    return len(topk & relevant) / len(relevant)


def reciprocal_rank(ranked_notes: list[str], relevant: set[str]) -> float:
    """1 / (rank da primeira nota relevante). Retorna 0.0 se nenhuma foi recuperada."""
    for rank, nid in enumerate(ranked_notes, start=1):
        if nid in relevant:
            return 1.0 / rank
    return 0.0


@dataclass
class QueryResult:
    """Resultado de avaliacao de uma unica consulta (auditavel)."""

    id: str
    query: str
    relevant: list[str]
    ranked_notes: list[str]
    first_relevant_rank: int | None  # None = nao recuperada no pool
    reciprocal_rank: float
    recall_at_k: dict[int, float] = field(default_factory=dict)


@dataclass
class EvalReport:
    """Agregado sobre todas as consultas."""

    n_queries: int
    k_values: list[int]
    mean_recall_at_k: dict[int, float]
    mrr: float
    per_query: list[QueryResult]


def evaluate_query(
    id: str,
    query: str,
    retrieved_note_ids: list[str],
    relevant_note_ids: list[str],
    k_values: list[int],
) -> QueryResult:
    """Avalia uma consulta a partir dos note_ids recuperados (ordem = ranking de chunks)."""
    ranked = dedupe_preserving_order(retrieved_note_ids)
    relevant = set(relevant_note_ids)

    first_rank: int | None = None
    for rank, nid in enumerate(ranked, start=1):
        if nid in relevant:
            first_rank = rank
            break

    return QueryResult(
        id=id,
        query=query,
        relevant=relevant_note_ids,
        ranked_notes=ranked,
        first_relevant_rank=first_rank,
        reciprocal_rank=reciprocal_rank(ranked, relevant),
        recall_at_k={k: recall_at_k(ranked, relevant, k) for k in k_values},
    )


def aggregate(results: list[QueryResult], k_values: list[int]) -> EvalReport:
    """Consolida QueryResults em medias (Recall@K por K e MRR)."""
    if not results:
        return EvalReport(0, k_values, {k: 0.0 for k in k_values}, 0.0, [])
    return EvalReport(
        n_queries=len(results),
        k_values=k_values,
        mean_recall_at_k={
            k: mean(r.recall_at_k[k] for r in results) for k in k_values
        },
        mrr=mean(r.reciprocal_rank for r in results),
        per_query=results,
    )
