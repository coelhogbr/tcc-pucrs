"""Recortes do acervo: a que notas a avaliação se restringe.

O acervo de 8k e o antigo de 1k convivem no mesmo conjunto de vetores: o recorte
de 1k é a lista das notas que a ingestão com `--limit 1000` produziu, aplicada
como filtro de `note_id` dentro do `$vectorSearch` (ADR-0003). Para reproduzir a
linha de base publicada, a lista tem de ser reconstruída do mesmo jeito que a
ingestão escolheu as notas — as primeiras linhas do arquivo de discharge, na
ordem do arquivo —, e por isso a ingestão e o recorte leem o arquivo pelo mesmo
`iter_discharge_rows`.

Sem Mongo nem torch: só o arquivo de discharge.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

# O texto de uma nota passa com folga do limite padrão do módulo csv (128 KiB).
_CSV_FIELD_SIZE_LIMIT = 10_000_000


def iter_discharge_rows(path: Path | str) -> Iterator[dict[str, str]]:
    """As linhas de `discharge.csv.gz`, uma nota por linha, na ordem do arquivo."""
    csv.field_size_limit(_CSV_FIELD_SIZE_LIMIT)
    with gzip.open(path, mode="rt", encoding="utf-8", newline="") as fh:
        yield from csv.DictReader(fh)


@dataclass(frozen=True)
class Cut:
    """Um recorte: as notas a que a busca se restringe, ou `None` para o acervo
    inteiro, e de onde a lista veio."""

    name: str
    note_ids: tuple[str, ...] | None
    source: str

    def describe(self) -> dict:
        """O que vai para o arquivo de resultado: nome, número de notas, origem e
        o hash da lista, que prende o número às notas exatas que o produziram."""
        digest = None
        if self.note_ids is not None:
            digest = "sha256:" + hashlib.sha256("\n".join(self.note_ids).encode("utf-8")).hexdigest()
        return {
            "name": self.name,
            "notes": None if self.note_ids is None else len(self.note_ids),
            "note_ids_sha256": digest,
            "source": self.source,
        }


# Sem filtro de nota: tudo o que o braço tem vetorizado.
FULL = Cut(name="full", note_ids=None, source="todas as notas com vetor no campo do braço")


def first_notes_cut(path: Path | str, limit: int) -> Cut:
    """As notas das primeiras `limit` linhas do arquivo de discharge — as mesmas
    que `ingest_discharge.py --limit <limit>` ingeriu.

    A ingestão conta linhas, não notas distintas; o recorte conta do mesmo jeito
    e só colapsa repetições, preservando a ordem da primeira aparição.
    """
    if limit <= 0:
        raise ValueError(f"O recorte precisa de ao menos uma nota; limite {limit}.")
    note_ids: dict[str, None] = {}
    for n, row in enumerate(iter_discharge_rows(path)):
        if n >= limit:
            break
        note_ids.setdefault(row["note_id"], None)
    return Cut(
        name=f"first-{limit}",
        note_ids=tuple(note_ids),
        source=f"{Path(path).name}, primeiras {limit} linhas (ordem da ingestão)",
    )
