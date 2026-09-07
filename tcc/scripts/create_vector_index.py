"""Cria (ou recria) o indice $vectorSearch sobre tcc_rag.notes.embedding.

Uso:
    python scripts/create_vector_index.py [--name notes_vector_index] [--dim 384] [--drop]

Notas:
- O Atlas Local (mongodb-atlas-local) implementa createSearchIndex via mongot.
- Indice e assincrono: depois do create, fica em status `pending` ate `ready`.
- O campo `section` e adicionado como filter pra permitir busca segmentada
  (ex: $vectorSearch + filter por section='Brief Hospital Course').
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="notes_vector_index", help="Nome do indice.")
    p.add_argument("--dim", type=int, default=384, help="Dimensao do vetor (default 384 = MiniLM).")
    p.add_argument("--drop", action="store_true", help="Dropa o indice antes de recriar.")
    p.add_argument("--wait", action="store_true", help="Bloqueia ate ficar READY.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")

    client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=5_000)
    coll = client[db_name]["notes"]

    existing = {idx["name"] for idx in coll.list_search_indexes()}
    print(f"[*] Indices de search existentes: {sorted(existing) or '(nenhum)'}")

    if args.name in existing:
        if args.drop:
            print(f"[*] Dropando indice {args.name}...")
            coll.drop_search_index(args.name)
            # Aguarda some.
            for _ in range(30):
                still = {i["name"] for i in coll.list_search_indexes()}
                if args.name not in still:
                    break
                time.sleep(1)
        else:
            print(f"[!] Indice {args.name} ja existe. Use --drop pra recriar.")
            return 0

    definition = {
        "fields": [
            {"type": "vector", "path": "embedding", "numDimensions": args.dim, "similarity": "cosine"},
            {"type": "filter", "path": "section"},
            {"type": "filter", "path": "embedding_model"},
        ]
    }
    model = SearchIndexModel(definition=definition, name=args.name, type="vectorSearch")
    print(f"[*] Criando indice {args.name} (dim={args.dim}, similarity=cosine)...")
    coll.create_search_index(model=model)
    print("[OK] create_search_index enviado.")

    if args.wait:
        print("[*] Aguardando READY...")
        for i in range(120):
            idx = next((x for x in coll.list_search_indexes() if x["name"] == args.name), None)
            if idx and idx.get("queryable"):
                print(f"[OK] {args.name} esta READY apos {i*2}s.")
                return 0
            time.sleep(2)
        print("[!] Timeout esperando READY. Cheque depois com list_search_indexes().")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
