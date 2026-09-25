"""Consulta julgada: "paciente diabético que sofreu amputação".

A consulta tem 185 notas certas no acervo de 8k, então o MRR, feito para uma
nota-alvo única, não diz nada sobre ela. Ela é medida por precisão@10 sobre
vizinhos julgados um a um, e pela fração do top-10 que vem de Family History.

Dois passos:

    # 1. Busca o top-10 de cada braço e grava o arquivo de julgamentos com os
    #    vizinhos ainda sem veredito (preserva os vereditos de um vizinho que já
    #    estava lá). Com --texts, grava também o texto das seções, para julgar,
    #    FORA do repositório: é texto do MIMIC.
    HF_HUB_OFFLINE=1 python scripts/judged_query.py fetch \\
        --out eval/judged/diabetic_amputation.json --texts /caminho/fora/do/repo.json

    # 2. Com os 30 vereditos preenchidos, monta o relatório.
    python scripts/judged_query.py report eval/judged/diabetic_amputation.json \\
        --out eval/judged/diabetic_amputation.md

A busca é a mesma do A/B (exata, acervo de 8k), mas o vizinho aqui é a seção, e
não a nota: o top-10 são as 10 seções mais próximas, sem colapsar por nota.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tcc_rag.arms import get_arm  # noqa: E402
from tcc_rag.judged_query import (  # noqa: E402
    ARM_NAMES,
    DEFAULT_K,
    merge_neighbors,
    render_markdown,
    summarize,
)

QUERY = "paciente diabético que sofreu amputação"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="Busca o top-K de cada braço e grava os vizinhos a julgar.")
    fetch.add_argument("--out", required=True, help="Arquivo de julgamentos (criado ou atualizado).")
    fetch.add_argument("--texts", default=None, help="Grava o texto das seções aqui (fora do repositório).")
    fetch.add_argument("-k", type=int, default=DEFAULT_K)

    report = sub.add_parser("report", help="Monta o relatório a partir dos vereditos.")
    report.add_argument("judged", help="Arquivo de julgamentos com todos os vereditos.")
    report.add_argument("--out", default=None, help="Grava o relatório aqui; sem ele, imprime.")
    return p.parse_args()


def fetch(args: argparse.Namespace) -> int:
    from dotenv import load_dotenv
    from pymongo import MongoClient

    from tcc_rag.cuts import FULL
    from tcc_rag.embeddings import load_embedder
    from tcc_rag.evaluation import result_config
    from tcc_rag.retrieval import retrieve

    load_dotenv()
    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")
    coll = MongoClient(uri, serverSelectionTimeoutMS=5_000)[db_name]["notes"]

    out = Path(args.out)
    judged = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    previous = {entry["arm"]: entry["neighbors"] for entry in judged.get("arms", [])}

    arms, texts = [], {}
    for name in ARM_NAMES:
        arm = get_arm(name)
        embedder = load_embedder(arm)
        # Mesma busca do A/B: exata, no acervo de 8k, sem filtro de seção.
        chunks = retrieve(coll=coll, query=QUERY, embedder=embedder, arm=arm, k=args.k, exact=True)
        found = [
            {"rank": rank, "note_id": ch.note_id, "section": ch.section, "score": round(ch.score, 4)}
            for rank, ch in enumerate(chunks, start=1)
        ]
        neighbors = merge_neighbors(found, previous.get(name, []))
        kept = sum(n["verdict"] is not None for n in neighbors)
        print(f"[*] {name}: {len(neighbors)} vizinhos, {kept} com veredito preservado")
        # Sem gold set: a relevância vem dos vereditos deste arquivo.
        config = result_config(
            arm=arm, gold=None, cut=FULL, pool=args.k, num_candidates=0, k_values=[args.k], exact=True
        )
        arms.append({"arm": name, "config": config, "neighbors": neighbors})
        texts[name] = [
            {"rank": rank, "note_id": ch.note_id, "section": ch.section, "text": ch.text}
            for rank, ch in enumerate(chunks, start=1)
        ]

    judged["query"] = QUERY
    judged["arms"] = arms
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(judged, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Vizinhos gravados em {out}")
    if args.texts:
        Path(args.texts).write_text(json.dumps(texts, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[!] Texto do MIMIC em {args.texts}: apague depois de julgar.")
    return 0


def report(args: argparse.Namespace) -> int:
    judged = json.loads(Path(args.judged).read_text(encoding="utf-8"))
    try:
        summaries = summarize(judged)
    except ValueError as exc:
        print(f"[X] {exc}", file=sys.stderr)
        return 1
    text = render_markdown(judged, summaries)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"[OK] Relatório em {args.out}")
    else:
        print(text, end="")
    return 0


def main() -> int:
    args = parse_args()
    return fetch(args) if args.command == "fetch" else report(args)


if __name__ == "__main__":
    sys.exit(main())
