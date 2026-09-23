"""Importa os vetores de um braco, gerados pelo codificador do lote.

Uso:
    python scripts/import_batch.py vetores/MiniLM@256 --arm MiniLM@256

Le `vectors.npy`, `ids.json` e `manifest.json` do diretorio e grava cada vetor
como vetor binario do Atlas (float32) no campo do braco. Antes de escrever
qualquer coisa, confere braco, dimensao, contagem e a impressao digital contra
uma exportacao fresca do acervo; qualquer divergencia aborta sem escrita.
Nunca toca o campo legado nem o de outro braco, e repetir e seguro.

Depois: `python scripts/create_vector_index.py --arm MiniLM@256 --wait`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import islice
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
from pymongo import MongoClient, UpdateOne  # noqa: E402

from tcc_rag.arms import ARMS, LEGACY, get_arm  # noqa: E402
from tcc_rag.batch import (  # noqa: E402
    BatchRefused,
    find_embeddable,
    fingerprint_of_export,
    plan_import,
)

_WRITE_CHUNK = 1_000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("batch_dir", type=Path, help="Diretorio do braco: vectors.npy, ids.json, manifest.json.")
    p.add_argument(
        "--arm",
        required=True,
        choices=[a.name for a in ARMS if a is not LEGACY],
        help="Braco em cujo campo os vetores serao gravados.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()
    arm = get_arm(args.arm)

    manifest = json.loads((args.batch_dir / "manifest.json").read_text())
    ids = json.loads((args.batch_dir / "ids.json").read_text())
    vectors = np.load(args.batch_dir / "vectors.npy", mmap_mode="r")

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")
    coll = MongoClient(uri, serverSelectionTimeoutMS=5_000)[db_name]["notes"]

    print(f"[*] Braco : {arm.name} (campo {arm.field}, dim {arm.dim})")
    print(f"[*] Lote  : {len(ids)} identificadores, manifesto de {manifest.get('arm')!r}")
    print("[*] Conferindo a impressao digital contra uma exportacao fresca do acervo...")
    current = fingerprint_of_export(find_embeddable(coll))

    try:
        writes = plan_import(arm, manifest, ids, vectors, current)
    except BatchRefused as exc:
        print(f"[X] Lote recusado, nada foi escrito: {exc}")
        return 1

    matched = modified = 0
    while chunk := list(islice(writes, _WRITE_CHUNK)):
        result = coll.bulk_write([UpdateOne(f, u) for f, u in chunk], ordered=False)
        matched += result.matched_count
        modified += result.modified_count

    print(f"[OK] {matched} secoes receberam vetor ({modified} mudaram de valor).")
    missing = len(ids) - matched
    if missing:
        print(f"[!] {missing} identificadores nao foram encontrados no acervo.")
    else:
        print("[OK] Nenhum identificador ausente.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
