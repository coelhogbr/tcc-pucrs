"""Monta a tabela do A/B de embeddings a partir dos arquivos de resultado.

Lê os 18 arquivos que `scripts/run_ab.sh` grava (um por célula: braço × versão
de idioma × recorte) e escreve a tabela consolidada em Markdown: MRR e Recall@K
por célula, o efeito do modelo, o efeito da janela e o rank da nota-alvo por
consulta. Recusa quando falta célula, quando uma repete ou quando as células
não saíram dos mesmos parâmetros de busca.

Uso:
    python scripts/build_ab_table.py eval/ab --out eval/ab/table.md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tcc_rag.ab_table import build_table, render_markdown  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_dir", help="Pasta com os arquivos de resultado das células (*.json).")
    p.add_argument("--out", default=None, help="Grava a tabela neste arquivo; sem ele, imprime.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    paths = sorted(Path(args.results_dir).glob("*.json"))
    results = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    try:
        table = build_table(results)
    except ValueError as exc:
        print(f"[X] {exc}", file=sys.stderr)
        return 1

    markdown = render_markdown(table)
    if args.out:
        Path(args.out).write_text(markdown, encoding="utf-8")
        print(f"[OK] Tabela de {len(paths)} células salva em {args.out}")
    else:
        print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
