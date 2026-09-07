"""Smoke test de retrieval com $vectorSearch.

Uso:
    python scripts/query_vector.py "query em texto livre" [-k 5] [--section "Brief Hospital Course"]

Embeda a query com o MESMO modelo usado na ingestao e roda um $vectorSearch.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402
from pymongo import MongoClient  # noqa: E402

from tcc_rag.embeddings import load_embedder  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("query", help="Texto da consulta.")
    p.add_argument("-k", type=int, default=5, help="Numero de resultados (default 5).")
    p.add_argument(
        "--section",
        default=None,
        help="Filtra por section (ex: 'Brief Hospital Course').",
    )
    p.add_argument(
        "--model",
        default=os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
    )
    p.add_argument("--index", default="notes_vector_index")
    p.add_argument("--num-candidates", type=int, default=100, help="Pool ANN (default 100).")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")

    client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=5_000)
    coll = client[db_name]["notes"]

    print(f"[*] Modelo: {args.model}")
    embedder = load_embedder(args.model)
    qvec = embedder.encode([args.query])[0].tolist()

    vector_stage: dict = {
        "$vectorSearch": {
            "index": args.index,
            "path": "embedding",
            "queryVector": qvec,
            "numCandidates": args.num_candidates,
            "limit": args.k,
        }
    }
    if args.section:
        vector_stage["$vectorSearch"]["filter"] = {"section": args.section}

    pipeline = [
        vector_stage,
        {"$project": {
            "_id": 0,
            "note_id": 1,
            "subject_id": 1,
            "section": 1,
            "section_order": 1,
            "char_count": 1,
            "score": {"$meta": "vectorSearchScore"},
            "text_preview": {"$substr": ["$text", 0, 240]},
        }},
    ]

    print(f"\n[*] Query: {args.query!r}")
    print(f"[*] k={args.k}  section={args.section!r}  index={args.index}\n")
    for i, doc in enumerate(coll.aggregate(pipeline), 1):
        print(f"--- #{i}  score={doc['score']:.4f}  section={doc['section']}  "
              f"subject={doc['subject_id']}  note={doc['note_id']}")
        preview = doc["text_preview"].replace("\n", " ")
        print(f"    {preview}...")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
