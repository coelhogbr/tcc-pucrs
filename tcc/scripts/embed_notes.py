"""Gera embeddings para os chunks ja ingeridos no MongoDB.

Uso:
    python scripts/embed_notes.py [--model NAME] [--batch-size 16] [--limit N] [--force]

Por default so embeda chunks sem embedding para o modelo atual (re-runs sao
idempotentes); `--force` re-embeda tudo. Ignora secoes da blocklist e chunks
com menos de MIN_CHARS caracteres.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402
from pymongo import MongoClient, UpdateOne  # noqa: E402
from tqdm import tqdm  # noqa: E402

from tcc_rag.embeddings import load_embedder  # noqa: E402

# Secoes que nao contribuem semanticamente pra retrieval clinico.
BLOCKLIST_SECTIONS: tuple[str, ...] = (
    "Header",
    "Service",
    "Attending",
    "Followup Instructions",
    "Discharge Disposition",
)

# Comprimento minimo (em chars) pra um chunk ser embedado.
MIN_CHARS = 50


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--model",
        default=os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        help="Modelo HuggingFace via sentence-transformers.",
    )
    p.add_argument("--batch-size", type=int, default=16, help="Batch size do encode (default 16).")
    p.add_argument("--limit", type=int, default=None, help="Limite de chunks (debug).")
    p.add_argument("--force", action="store_true", help="Re-embeda tudo, ignorando embeddings existentes.")
    return p.parse_args()


def build_query(model_name: str, force: bool) -> dict:
    q: dict = {
        "section": {"$nin": list(BLOCKLIST_SECTIONS)},
        "char_count": {"$gte": MIN_CHARS},
    }
    if not force:
        # Pula docs que ja tem embedding gerado por ESTE modelo.
        q["$or"] = [
            {"embedding": {"$exists": False}},
            {"embedding_model": {"$ne": model_name}},
        ]
    return q


def main() -> int:
    args = parse_args()
    load_dotenv()

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")

    print(f"[*] Mongo : {uri}")
    print(f"[*] DB    : {db_name}")
    print(f"[*] Modelo: {args.model}")
    print(f"[*] Batch : {args.batch_size}")

    client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=5_000)
    coll = client[db_name]["notes"]

    query = build_query(args.model, args.force)
    pending = coll.count_documents(query)
    if args.limit:
        pending = min(pending, args.limit)
    print(f"[*] Chunks pendentes: {pending}")
    if pending == 0:
        print("[OK] Nada a fazer.")
        return 0

    print("[*] Carregando modelo (pode baixar de HuggingFace na primeira vez)...")
    t0 = time.time()
    embedder = load_embedder(args.model)
    print(f"[OK] Modelo carregado em {time.time()-t0:.1f}s. dim={embedder.dim}")

    # Cursor projetado: so puxa o que precisamos (text + _id).
    cursor = coll.find(query, projection={"_id": 1, "text": 1}).batch_size(args.batch_size * 4)
    if args.limit:
        cursor = cursor.limit(args.limit)

    batch_ids: list = []
    batch_texts: list[str] = []
    done = 0
    t_start = time.time()

    with tqdm(total=pending, desc="embeddings") as pbar:
        for doc in cursor:
            batch_ids.append(doc["_id"])
            batch_texts.append(doc["text"])

            if len(batch_texts) >= args.batch_size:
                done += flush(coll, embedder, batch_ids, batch_texts)
                batch_ids.clear()
                batch_texts.clear()
                pbar.update(args.batch_size)

        if batch_texts:
            done += flush(coll, embedder, batch_ids, batch_texts)
            pbar.update(len(batch_texts))

    elapsed = time.time() - t_start
    rate = done / elapsed if elapsed > 0 else 0
    print(f"\n[OK] {done} embeddings em {elapsed:.1f}s ({rate:.1f} chunks/s).")
    return 0


def flush(coll, embedder, ids: list, texts: list[str]) -> int:
    vectors = embedder.encode(texts, batch_size=len(texts))
    ops = [
        UpdateOne(
            {"_id": _id},
            {"$set": {
                "embedding": vec.tolist(),
                "embedding_model": embedder.name,
                "embedding_dim": embedder.dim,
            }},
        )
        for _id, vec in zip(ids, vectors)
    ]
    result = coll.bulk_write(ops, ordered=False)
    return result.modified_count + result.upserted_count


if __name__ == "__main__":
    sys.exit(main())
