"""Avaliacao da recuperacao: Recall@K e MRR.

Le um conjunto de consultas de teste com gabarito (eval/gold_set.json), roda o
retrieval vetorial de cada uma e computa as metricas.

Uso:
    HF_HUB_OFFLINE=1 python scripts/evaluate_retrieval.py
    HF_HUB_OFFLINE=1 python scripts/evaluate_retrieval.py -k 1 3 5 10 --out eval/results.json
    HF_HUB_OFFLINE=1 python scripts/evaluate_retrieval.py --arm MiniLM@256

`--pool` e quantos chunks o vectorSearch retorna antes de colapsar em notas
unicas; precisa ser >= o maior K.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402
from pymongo import MongoClient  # noqa: E402

from tcc_rag.arms import add_arm_argument, resolve_arm  # noqa: E402
from tcc_rag.embeddings import load_embedder  # noqa: E402
from tcc_rag.evaluation import aggregate, evaluate_query  # noqa: E402
from tcc_rag.retrieval import retrieve  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gold", default="eval/gold_set.json", help="Caminho do gold set JSON.")
    p.add_argument(
        "-k",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10],
        help="Valores de K para Recall@K (default: 1 3 5 10).",
    )
    p.add_argument(
        "--pool",
        type=int,
        default=50,
        help="Chunks retornados pelo vectorSearch antes de dedup por nota (>= maior K).",
    )
    add_arm_argument(p)
    p.add_argument("--num-candidates", type=int, default=200)
    p.add_argument("--out", default=None, help="Salva resultados detalhados em JSON.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()
    arm = resolve_arm(args.arm)

    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    queries = gold["queries"]
    k_values = sorted(args.k)
    max_k = max(k_values)
    if args.pool < max_k:
        print(f"[!] --pool ({args.pool}) < maior K ({max_k}); ajustando pool={max_k}.")
        args.pool = max_k

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")
    client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=5_000)
    coll = client[db_name]["notes"]

    print(f"[*] Braco: {arm.name}  ({arm.model}@{arm.window}, campo {arm.field})")
    embedder = load_embedder(arm)
    print(f"[*] Gold set: {args.gold}  ({len(queries)} consultas)")
    print(f"[*] pool={args.pool}  K={k_values}  index={arm.index}  device={embedder.device}\n")

    results = []
    t0 = time.perf_counter()
    for q in queries:
        chunks = retrieve(
            coll=coll,
            query=q["query"],
            embedder=embedder,
            arm=arm,
            k=args.pool,
            num_candidates=args.num_candidates,
        )
        retrieved_note_ids = [ch.note_id for ch in chunks]
        results.append(
            evaluate_query(
                id=q["id"],
                query=q["query"],
                retrieved_note_ids=retrieved_note_ids,
                relevant_note_ids=q["relevant_note_ids"],
                k_values=k_values,
            )
        )
    elapsed = time.perf_counter() - t0

    report = aggregate(results, k_values)

    # --- tabela por consulta ---
    rank_col = "rank"
    rc_cols = "  ".join(f"R@{k}" for k in k_values)
    print(f"{'id':<5} {rank_col:>5} {'RR':>6}  {rc_cols}  query")
    print("-" * 92)
    for r in report.per_query:
        rank_s = str(r.first_relevant_rank) if r.first_relevant_rank else "-"
        rc = "  ".join(f"{int(r.recall_at_k[k]):>3d}" for k in k_values)
        print(f"{r.id:<5} {rank_s:>5} {r.reciprocal_rank:>6.3f}  {rc}  {r.query[:48]}")

    # --- agregado ---
    print("\n" + "=" * 40)
    print(f"Consultas avaliadas : {report.n_queries}")
    for k in k_values:
        print(f"Recall@{k:<2}          : {report.mean_recall_at_k[k]:.3f}")
    print(f"MRR                 : {report.mrr:.3f}")
    print(f"Tempo total         : {elapsed:.1f}s  ({elapsed/len(queries)*1000:.0f} ms/consulta)")
    print("=" * 40)

    if args.out:
        out = {
            "config": {
                "gold": args.gold,
                "arm": arm.name,
                "embedding_model": arm.model,
                "model_revision": arm.revision,
                "window": arm.window,
                "field": arm.field,
                "index": arm.index,
                "pool": args.pool,
                "num_candidates": args.num_candidates,
                "k_values": k_values,
            },
            "aggregate": {
                "n_queries": report.n_queries,
                "mean_recall_at_k": report.mean_recall_at_k,
                "mrr": report.mrr,
                "elapsed_s": round(elapsed, 2),
            },
            "per_query": [
                {
                    "id": r.id,
                    "query": r.query,
                    "relevant": r.relevant,
                    "first_relevant_rank": r.first_relevant_rank,
                    "reciprocal_rank": round(r.reciprocal_rank, 4),
                    "recall_at_k": r.recall_at_k,
                    "ranked_notes_top10": r.ranked_notes[:10],
                }
                for r in report.per_query
            ],
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
        print(f"[OK] Resultados salvos em {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
