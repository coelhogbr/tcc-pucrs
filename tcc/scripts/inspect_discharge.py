"""Inspeciona a primeira nota de discharge.csv.gz para entender:
- schema (colunas, tipos)
- estrutura textual da nota (cabecalhos de secao)

NAO escreve nada no Mongo. Apenas imprime no stdout.
"""

from __future__ import annotations

import csv
import gzip
import os
import re
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

NOTES_DIR = Path(os.environ.get("MIMIC_NOTES_DIR", "./dataset/mimic-iv-note/2.2/note"))
DISCHARGE = NOTES_DIR / "discharge.csv.gz"


def main() -> None:
    if not DISCHARGE.exists():
        raise SystemExit(f"Nao encontrei {DISCHARGE}")

    csv.field_size_limit(10_000_000)  # notas sao longas

    print(f"[*] Lendo {DISCHARGE}")
    with gzip.open(DISCHARGE, mode="rt", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        print(f"[*] Colunas: {reader.fieldnames}\n")

        # Pega 3 notas para variar amostra
        for i, row in enumerate(reader):
            if i >= 3:
                break
            print("=" * 80)
            print(f"NOTA #{i+1}")
            print(f"  note_id     : {row.get('note_id')}")
            print(f"  subject_id  : {row.get('subject_id')}")
            print(f"  hadm_id     : {row.get('hadm_id')}")
            print(f"  note_type   : {row.get('note_type')}")
            print(f"  note_seq    : {row.get('note_seq')}")
            print(f"  charttime   : {row.get('charttime')}")
            print(f"  storetime   : {row.get('storetime')}")
            text = row.get("text") or ""
            print(f"  text length : {len(text)} chars, {text.count(chr(10))} linhas")
            print()

            # Detecta cabecalhos: linhas que terminam com ':' e tem ate ~50 chars
            print("  --- cabeçalhos detectados (linhas terminando em ':') ---")
            headers = []
            for line in text.splitlines():
                stripped = line.strip()
                # Heuristica: linha curta terminando em ':', sem virgulas no meio
                if (
                    stripped.endswith(":")
                    and 3 <= len(stripped) <= 60
                    and re.match(r"^[A-Z][A-Za-z &/,\-\.\(\)]+:$", stripped)
                ):
                    headers.append(stripped)
            for h in headers:
                print(f"    {h}")

            print("\n  --- primeiros 600 chars do texto ---")
            print(text[:600])
            print()


if __name__ == "__main__":
    main()
