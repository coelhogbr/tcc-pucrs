"""O lote: a travessia das seções entre o notebook e o desktop (ADR-0003).

O notebook exporta as seções embedáveis num `.jsonl` — uma seção por linha,
só identificador e texto —, o codificador autocontido (`scripts/encode_batch.py`)
devolve por braço os vetores, a lista ordenada de identificadores e um
manifesto, e o notebook importa. Este módulo é o lado do notebook: o que entra
na exportação, a impressão digital dela e as escritas da importação.

A impressão digital é o sha256 dos bytes exportados. O codificador faz o hash
do arquivo que recebeu e o grava no manifesto; a importação refaz a exportação
do acervo atual e só aceita o lote se os dois baterem — vetores de uma
exportação antiga nunca são presos a seções que mudaram.

Sem Mongo, rede nem torch: os documentos entram como dicts, e as escritas saem
como pares (filtro, update) que o script embrulha em `UpdateOne`.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import BinaryIO

import numpy as np
from bson import ObjectId
from bson.binary import Binary, BinaryVectorDtype

from tcc_rag.arms import LEGACY, Arm

# Seções que não contribuem semanticamente para a recuperação clínica.
BLOCKLIST_SECTIONS: tuple[str, ...] = (
    "Header",
    "Service",
    "Attending",
    "Followup Instructions",
    "Discharge Disposition",
)

# Comprimento mínimo (em caracteres) para uma seção ser embedada.
MIN_CHARS = 50

# O que a exportação lê do Mongo: o filtro das seções embedáveis, os campos
# necessários e a ordem (a do índice único de ingestão, então não custa nada).
EMBEDDABLE_QUERY: dict = {
    "section": {"$nin": list(BLOCKLIST_SECTIONS)},
    "char_count": {"$gte": MIN_CHARS},
}
EXPORT_PROJECTION: dict = {
    "_id": 1, "note_id": 1, "section_order": 1, "section": 1, "text": 1, "char_count": 1,
}
EXPORT_SORT: list[tuple[str, int]] = [("note_id", 1), ("section_order", 1)]


class BatchRefused(Exception):
    """O lote não bate com o braço ou com o acervo; nada foi escrito."""


@dataclass(frozen=True)
class ExportSummary:
    sections: int
    size_bytes: int
    fingerprint: str


class _HashSink:
    """Destino que descarta os bytes: a "exportação fresca" da importação só
    quer o hash, que `export_batch` calcula de qualquer jeito."""

    def write(self, data: bytes) -> None:
        pass


def find_embeddable(coll):
    """As seções embedáveis de uma coleção, na ordem da exportação. A
    exportação e a conferência da importação leem por aqui, para que as duas
    nunca divirjam."""
    return coll.find(EMBEDDABLE_QUERY, projection=EXPORT_PROJECTION).sort(EXPORT_SORT)


def is_embeddable(doc: Mapping) -> bool:
    """O mesmo critério de `EMBEDDABLE_QUERY`, para documentos já lidos."""
    return doc["section"] not in BLOCKLIST_SECTIONS and doc["char_count"] >= MIN_CHARS


def export_batch(docs: Iterable[Mapping], sink: BinaryIO) -> ExportSummary:
    """Escreve em `sink` uma linha JSON `{"id", "text"}` por seção embedável,
    por nota e depois pela ordem da seção, e devolve contagem, tamanho e hash.

    Ordena aqui mesmo que a consulta já venha ordenada: o arquivo não pode
    depender da ordem em que o Mongo devolve os documentos.
    """
    rows = sorted(
        (d for d in docs if is_embeddable(d)),
        key=lambda d: (d["note_id"], d["section_order"]),
    )
    digest = hashlib.sha256()
    size = 0
    for d in rows:
        line = json.dumps(
            {"id": str(d["_id"]), "text": d["text"]}, ensure_ascii=False, separators=(",", ":")
        )
        data = (line + "\n").encode("utf-8")
        digest.update(data)
        sink.write(data)
        size += len(data)
    return ExportSummary(sections=len(rows), size_bytes=size, fingerprint=f"sha256:{digest.hexdigest()}")


def fingerprint_of_export(docs: Iterable[Mapping]) -> str:
    """A impressão digital que uma exportação destes documentos teria."""
    return export_batch(docs, _HashSink()).fingerprint


def plan_import(
    arm: Arm,
    manifest: Mapping,
    ids: Sequence[str],
    vectors: np.ndarray,
    current_fingerprint: str,
) -> Iterator[tuple[dict, dict]]:
    """Confere o lote e devolve as escritas `$set` do campo do braço.

    Toda conferência acontece antes do primeiro par sair: um lote recusado não
    produz escrita nenhuma. As escritas são chaveadas pelo `_id` e só tocam
    `arm.field`, então repetir a importação deixa o banco igual.
    """
    if arm.field == LEGACY.field:
        raise BatchRefused(f"O braço {arm.name!r} é o legado; lote nenhum grava no campo dele.")
    if manifest.get("arm") != arm.name:
        raise BatchRefused(f"O manifesto é do braço {manifest.get('arm')!r}, não de {arm.name!r}.")
    if manifest.get("dim") != arm.dim or vectors.ndim != 2 or vectors.shape[1] != arm.dim:
        raise BatchRefused(
            f"Dimensão errada para {arm.name!r} ({arm.dim}): manifesto {manifest.get('dim')}, "
            f"vetores {vectors.shape}."
        )
    if len(vectors) != len(ids):
        raise BatchRefused(f"{len(vectors)} vetores para {len(ids)} identificadores.")
    if manifest.get("input_fingerprint") != current_fingerprint:
        raise BatchRefused(
            "A impressão digital do lote não bate com uma exportação fresca do acervo: "
            f"lote {manifest.get('input_fingerprint')}, acervo {current_fingerprint}."
        )
    return _writes(arm, ids, vectors)


def _writes(arm: Arm, ids: Sequence[str], vectors: np.ndarray) -> Iterator[tuple[dict, dict]]:
    for _id, vec in zip(ids, vectors):
        value = Binary.from_vector(np.asarray(vec, dtype=np.float32).tolist(), BinaryVectorDtype.FLOAT32)
        yield {"_id": ObjectId(_id)}, {"$set": {arm.field: value}}
