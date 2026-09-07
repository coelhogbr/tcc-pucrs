"""Smoke test: conecta no Mongo, valida que o Atlas Local responde e
que o Vector Search engine (mongot) esta presente."""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import PyMongoError


def main() -> int:
    load_dotenv()
    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")

    print(f"[*] Conectando em: {uri}")
    client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=5_000)

    try:
        info = client.admin.command("hello")
    except PyMongoError as exc:
        print(f"[X] Falha ao conectar: {exc}")
        return 1

    print(f"[OK] hello.ok = {info.get('ok')}, isWritablePrimary = {info.get('isWritablePrimary')}")
    print(f"[OK] server version = {client.server_info().get('version')}")

    # Atlas Local expoe modulos extras (mongot). Listar databases existentes ajuda a verificar.
    dbs = client.list_database_names()
    print(f"[OK] databases visiveis: {dbs}")

    # Testa write/read num namespace de smoke.
    db = client[db_name]
    coll = db["_smoke"]
    coll.delete_many({})
    coll.insert_one({"hello": "tcc", "phase": 0})
    found = coll.find_one({"hello": "tcc"})
    print(f"[OK] insert/find round-trip: {found}")
    coll.delete_many({})

    # Verifica se o Atlas Search esta disponivel (so existe na imagem atlas-local, nao em mongo:latest).
    try:
        result = db.command({"listSearchIndexes": "_smoke"})
        print(f"[OK] listSearchIndexes respondeu (Atlas Search disponivel): {result.get('ok')}")
    except PyMongoError as exc:
        print(f"[!] listSearchIndexes falhou: {exc}")
        print("    Isso provavelmente significa que voce esta em um mongod comum, nao no Atlas Local.")
        return 2

    print("\n=== SMOKE TEST OK ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
