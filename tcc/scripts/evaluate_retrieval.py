"""Avaliacao da recuperacao: Recall@K e MRR.

Le um conjunto de consultas de teste com gabarito (eval/gold_set.json), roda o
retrieval vetorial de cada uma e computa as metricas.

Uso:
    HF_HUB_OFFLINE=1 python scripts/evaluate_retrieval.py
    HF_HUB_OFFLINE=1 python scripts/evaluate_retrieval.py -k 1 3 5 10 --out eval/results.json
    HF_HUB_OFFLINE=1 python scripts/evaluate_retrieval.py --arm MiniLM@256
    HF_HUB_OFFLINE=1 python scripts/evaluate_retrieval.py --arm MiniLM@256 \
        --first-notes 1000 --expect-mrr 0.882 --out eval/validation/minilm_256_first_1000.json

`--pool` e quantos chunks o vectorSearch retorna antes de colapsar em notas
unicas; precisa ser >= o maior K.

`--first-notes N` restringe a busca as notas das N primeiras linhas do arquivo
de discharge (as que `ingest_discharge.py --limit N` ingeriu), como filtro de
`note_id` dentro do vectorSearch. Sem ele, a busca cobre o acervo inteiro.

`--exact` troca o ANN (pool de `--num-candidates`) pela busca exata, que nao
depende do grafo HNSW do indice.

`--expect-mrr` compara o MRR com um valor publicado e diz se reproduziu.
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
from tcc_rag.cuts import FULL, first_notes_cut  # noqa: E402
from tcc_rag.embeddings import load_embedder  # noqa: E402
from tcc_rag.evaluation import (  # noqa: E402
    aggregate,
    check_reproduction,
    evaluate_query,
    result_config,
)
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
    p.add_argument(
        "--exact",
        action="store_true",
        help="Busca exata (ENN) em vez de ANN; --num-candidates deixa de valer.",
    )
    p.add_argument(
        "--first-notes",
        type=int,
        default=None,
        metavar="N",
        help="Restringe a busca as notas das N primeiras linhas do discharge (recorte de 1k: 1000).",
    )
    p.add_argument(
        "--expect-mrr",
        type=float,
        default=None,
        help="MRR publicado a reproduzir (tres casas); o resultado diz se bateu e por quanto diverge.",
    )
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

    if args.first_notes is None:
        cut = FULL
    else:
        notes_dir = Path(os.environ.get("MIMIC_NOTES_DIR", "./dataset/mimic-iv-note/2.2/note"))
        cut = first_notes_cut(notes_dir / "discharge.csv.gz", args.first_notes)

    # O que a busca de fato enxerga: secoes com vetor no campo do braco, dentro
    # do recorte. Um campo vazio ou um recorte que nao casa com o acervo
    # aparecem aqui, e nao como MRR baixo.
    searchable_match: dict = {arm.field: {"$exists": True}}
    if cut.note_ids is not None:
        searchable_match["note_id"] = {"$in": list(cut.note_ids)}
    searchable = {
        "sections": coll.count_documents(searchable_match),
        "notes": len(coll.distinct("note_id", searchable_match)),
    }

    print(f"[*] Braco: {arm.name}  ({arm.model}@{arm.window}, campo {arm.field})")
    embedder = load_embedder(arm)
    print(f"[*] Gold set: {args.gold}  ({len(queries)} consultas)")
    print(
        f"[*] Recorte: {cut.name}  ({cut.source}); buscavel: "
        f"{searchable['notes']} notas, {searchable['sections']} secoes"
    )
    if searchable["sections"] == 0:
        print(f"[X] Nenhuma secao com vetor em {arm.field!r} no recorte.", file=sys.stderr)
        return 1
    search = "exata" if args.exact else f"ANN num_candidates={args.num_candidates}"
    print(f"[*] pool={args.pool}  K={k_values}  busca={search}  index={arm.index}  device={embedder.device}\n")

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
            note_ids=cut.note_ids,
            exact=args.exact,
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

    reproduction = None
    if args.expect_mrr is not None:
        reproduction = check_reproduction(obtained=report.mrr, published=args.expect_mrr)
        verdict = "REPRODUZIDO" if reproduction["reproduced"] else "NAO REPRODUZIDO"
        print(
            f"[{'OK' if reproduction['reproduced'] else 'X'}] MRR publicado {args.expect_mrr:.3f}, "
            f"obtido {report.mrr:.4f} (diferenca {reproduction['difference']:+.4f}): {verdict}"
        )

    if args.out:
        out = {
            "config": result_config(
                arm=arm,
                gold=args.gold,
                cut=cut,
                pool=args.pool,
                num_candidates=args.num_candidates,
                k_values=k_values,
                exact=args.exact,
            ),
            "searchable": searchable,
            "reproduction": reproduction,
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

    # O arquivo sai mesmo quando nao reproduz: e ele que registra a divergencia.
    if reproduction is not None and not reproduction["reproduced"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
