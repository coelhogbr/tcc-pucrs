"""Cria (ou recria) o indice $vectorSearch de um braco sobre tcc_rag.notes.

Uso:
    python scripts/create_vector_index.py [--arm NOME] [--drop] [--wait]

Com `--wait` e o indice ja existente (sem `--drop`), so espera ele ficar
queryable: e o passo depois de uma importacao.

Campo, nome do indice e dimensao vem do registro de bracos (`tcc_rag.arms`);
sem `--arm`, vale `EMBEDDING_ARM` ou o braco padrao (bge-m3@8192).

Notas:
- O Atlas Local (mongodb-atlas-local) implementa createSearchIndex via mongot.
- Indice e assincrono: depois do create, fica em status `pending` ate `ready`.
- `section` e `note_id` entram como filter: busca segmentada por secao
  (ex: section='Brief Hospital Course') e recorte por nota.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.operations import SearchIndexModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tcc_rag.arms import (  # noqa: E402
    add_arm_argument,
    resolve_arm,
    vector_index_definition,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    add_arm_argument(p)
    p.add_argument("--drop", action="store_true", help="Dropa o indice antes de recriar.")
    p.add_argument("--wait", action="store_true", help="Bloqueia ate ficar READY.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()
    arm = resolve_arm(args.arm)

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")

    client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=5_000)
    coll = client[db_name]["notes"]

    existing = {idx["name"] for idx in coll.list_search_indexes()}
    print(f"[*] Indices de search existentes: {sorted(existing) or '(nenhum)'}")

    if arm.index in existing:
        if args.drop:
            print(f"[*] Dropando indice {arm.index}...")
            coll.drop_search_index(arm.index)
            # Aguarda some.
            for _ in range(30):
                still = {i["name"] for i in coll.list_search_indexes()}
                if arm.index not in still:
                    break
                time.sleep(1)
        elif args.wait:
            # Depois de uma importacao, o indice existente absorve os vetores
            # novos sozinho; basta esperar ele voltar a responder.
            print(f"[*] Indice {arm.index} ja existe; aguardando queryable...")
            return wait_queryable(coll, arm.index)
        else:
            print(f"[!] Indice {arm.index} ja existe. Use --drop pra recriar.")
            return 0

    model = SearchIndexModel(
        definition=vector_index_definition(arm), name=arm.index, type="vectorSearch"
    )
    print(
        f"[*] Criando indice {arm.index} do braco {arm.name} "
        f"(campo={arm.field}, dim={arm.dim}, similarity=cosine)..."
    )
    coll.create_search_index(model=model)
    print("[OK] create_search_index enviado.")

    if args.wait:
        print("[*] Aguardando READY...")
        return wait_queryable(coll, arm.index)

    return 0


def wait_queryable(coll, index: str) -> int:
    for i in range(120):
        idx = next((x for x in coll.list_search_indexes() if x["name"] == index), None)
        if idx and idx.get("queryable") and idx.get("status", "READY") == "READY":
            print(f"[OK] {index} esta READY apos {i*2}s.")
            return 0
        time.sleep(2)
    print("[!] Timeout esperando READY. Cheque depois com list_search_indexes().")
    return 1


if __name__ == "__main__":
    sys.exit(main())
