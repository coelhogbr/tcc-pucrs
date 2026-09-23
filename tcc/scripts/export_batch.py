"""Exporta as secoes embedaveis do acervo para o lote que vai ao desktop.

Uso:
    python scripts/export_batch.py --out /media/pendrive/sections.jsonl

Uma secao por linha, so `id` e `text`, por nota e depois pela ordem da secao,
com a mesma blocklist e o mesmo comprimento minimo do embedding legado
(`tcc_rag.batch`). Duas exportacoes do mesmo acervo dao o mesmo arquivo.

O arquivo leva texto do MIMIC para fora desta maquina (ADR-0003): apague-o do
pendrive e do desktop quando os vetores voltarem.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402
from pymongo import MongoClient  # noqa: E402

from tcc_rag.batch import export_batch, find_embeddable  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="Arquivo .jsonl de saida.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")
    coll = MongoClient(uri, serverSelectionTimeoutMS=5_000)[db_name]["notes"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as fh:
        summary = export_batch(find_embeddable(coll), fh)

    print(f"[OK] {summary.sections} secoes em {args.out}")
    print(f"     tamanho    : {summary.size_bytes / 1e6:.1f} MB")
    print(f"     impressao  : {summary.fingerprint}")
    print(
        "[!] Este arquivo leva texto do MIMIC. Quando os vetores voltarem, apague-o "
        "do pendrive e do desktop (ADR-0003)."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
