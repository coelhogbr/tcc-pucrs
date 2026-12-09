"""Metricas de avaliacao de recuperacao: Recall@K e MRR.

Funcoes puras: recebem listas de note_ids recuperados e o conjunto-gabarito,
sem conhecer Mongo nem embeddings. A relevancia e no nivel da nota, entao os
chunks recuperados sao colapsados em notas unicas (ordem de primeira aparicao)
antes de medir.

    Recall@K = |relevantes ∩ top-K notas| / |relevantes|
    RR       = 1 / rank da primeira nota relevante  (0 se nenhuma no pool)
    MRR      = media dos RR sobre todas as consultas

Para uma consulta com muitas notas certas, em que o MRR nao diz nada, a medida e
sobre vizinhos (secoes) julgados um a um, na ordem do ranking:

    Precisao@K    = |vizinhos julgados relevantes no top-K| / K
    Fracao de secao = |vizinhos do top-K vindos da secao S| / K

Tambem monta a procedencia de todo arquivo de resultado (`result_config`) e o
veredito de reproducao de um MRR publicado (`check_reproduction`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

from tcc_rag.arms import Arm
from tcc_rag.cuts import Cut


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


def _top_k(items: list, k: int, what: str) -> list:
    """Os K primeiros, recusando K invalido ou menos de K itens: um vizinho que
    falta nao pode contar como erro em silencio."""
    if k < 1:
        raise ValueError(f"K precisa ser >= 1, veio {k}.")
    if len(items) < k:
        raise ValueError(f"{len(items)} {what} para K={k}.")
    return items[:k]


def precision_at_k(verdicts: list[bool], k: int) -> float:
    """Fracao dos K primeiros vizinhos julgados relevantes (`verdicts` em ordem de rank)."""
    return sum(_top_k(verdicts, k, "vizinhos julgados")) / k


def section_fraction(sections: list[str], section: str, k: int) -> float:
    """Fracao dos K primeiros vizinhos vindos da secao `section` (nome exato)."""
    return sum(s == section for s in _top_k(sections, k, "vizinhos")) / k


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


def result_config(
    arm: Arm,
    gold: str,
    cut: Cut,
    pool: int,
    num_candidates: int,
    k_values: list[int],
    exact: bool = False,
    *,
    query_rewrite: str,
    searchable: dict,
) -> dict:
    """A procedencia de um arquivo de resultado: braco, revisao do modelo, gold
    set, recorte, parametros da busca, estado da reescrita da consulta de busca
    e o que a busca enxergava (secoes e notas com vetor no recorte). Sem ela, um
    numero do volume nao diz de onde veio, nem de que acervo. Na busca exata nao
    ha pool de candidatos: `num_candidates` vai nulo, para que o arquivo nao
    sugira um parametro que nao agiu."""
    return {
        "arm": arm.name,
        "embedding_model": arm.model,
        "model_revision": arm.revision,
        "window": arm.window,
        "field": arm.field,
        "index": arm.index,
        "gold": gold,
        "cut": cut.describe(),
        "pool": pool,
        "exact": exact,
        "num_candidates": None if exact else num_candidates,
        "k_values": k_values,
        "query_rewrite": query_rewrite,
        "searchable": searchable,
    }


def check_reproduction(obtained: float, published: float, decimals: int = 3) -> dict:
    """Se o MRR obtido reproduz o publicado na precisao em que foi publicado.

    Publicado com tres casas, 0,812 cobre [0,8115; 0,8125]: o 0,8125 da
    execucao de referencia arredonda para ele. A faixa nao prova que cada
    consulta caiu no mesmo rank; isso se confere comparando por consulta.
    """
    tolerance = 0.5 * 10**-decimals
    difference = obtained - published
    return {
        "published": published,
        "obtained": obtained,
        "difference": round(difference, decimals + 1),
        # A folga absorve o erro de float: 0,8125 - 0,812 sai um fio acima de 0,0005.
        "reproduced": abs(difference) <= tolerance + 1e-12,
    }
