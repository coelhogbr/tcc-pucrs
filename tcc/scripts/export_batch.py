"""Exporta as secoes embedaveis do acervo para o lote que vai ao desktop.

Uso:
    python scripts/export_batch.py --out /media/pendrive/sections.jsonl
    python scripts/export_batch.py --out delta/MiniLM@256.jsonl --delta --arm MiniLM@256

Uma secao por linha, so `id` e `text`, por nota e depois pela ordem da secao,
com a blocklist e o comprimento minimo por secao de `tcc_rag.batch`. Duas
exportacoes do mesmo acervo dao o mesmo arquivo.

Com `--delta`, so as secoes embedaveis que ainda nao tem o vetor do braco: o
lote pequeno que a CPU deste notebook embeda (ADR-0003), sem o texto sair da
maquina. Importe com `import_batch.py --delta`.

O arquivo completo leva texto do MIMIC para fora desta maquina (ADR-0003):
apague-o do pendrive e do desktop quando os vetores voltarem.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402
from pymongo import MongoClient  # noqa: E402

from tcc_rag.arms import ARM_NAMES, get_arm  # noqa: E402
from tcc_rag.batch import (  # noqa: E402
    export_batch,
    export_delta,
    find_embeddable,
    find_embeddable_marking_vector,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="Arquivo .jsonl de saida.")
    p.add_argument("--delta", action="store_true", help="So as secoes sem o vetor do braco de --arm.")
    p.add_argument("--arm", choices=ARM_NAMES, help="Braco cujo vetor o --delta procura.")
    args = p.parse_args()
    if args.delta and args.arm is None:
        p.error("--delta exige --arm.")
    return args


def main() -> int:
    args = parse_args()
    load_dotenv()

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")
    coll = MongoClient(uri, serverSelectionTimeoutMS=5_000)[db_name]["notes"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as fh:
        if args.delta:
            summary = export_delta(find_embeddable_marking_vector(coll, get_arm(args.arm)), fh)
        else:
            summary = export_batch(find_embeddable(coll), fh)

    kind = f"secoes sem vetor de {args.arm}" if args.delta else "secoes"
    print(f"[OK] {summary.sections} {kind} em {args.out}")
    print(f"     tamanho    : {summary.size_bytes / 1e6:.1f} MB")
    print(f"     impressao  : {summary.fingerprint}")
    if args.delta:
        print(
            "[*] Embede aqui mesmo, na CPU: "
            f"python scripts/encode_batch.py {args.out} --out <dir> --arms {args.arm} --cpu"
        )
    else:
        print(
            "[!] Este arquivo leva texto do MIMIC. Quando os vetores voltarem, apague-o "
            "do pendrive e do desktop (ADR-0003)."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
