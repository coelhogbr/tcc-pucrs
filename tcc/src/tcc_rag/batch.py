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

from tcc_rag.arms import Arm

# Seções que não contribuem semanticamente para a recuperação clínica.
BLOCKLIST_SECTIONS: tuple[str, ...] = (
    "Header",
    "Service",
    "Attending",
    "Followup Instructions",
    "Discharge Disposition",
)

# Comprimento mínimo (em caracteres) para uma seção ser embedada. Discharge
# Diagnosis e Chief Complaint curtos são os mais limpos da nota ("Pneumonia",
# "Acute appendicitis"): com o mínimo geral, 41% dos DX e 92% dos CC ficavam
# sem vetor (`.scratch/nota-do-caso/issues/03`).
MIN_CHARS = 50
MIN_CHARS_BY_SECTION: dict[str, int] = {
    "Discharge Diagnosis": 3,
    "Chief Complaint": 3,
}


def min_chars(section: str) -> int:
    """O comprimento mínimo para uma seção com esse nome ser embedada."""
    return MIN_CHARS_BY_SECTION.get(section, MIN_CHARS)


def _embeddable_query() -> dict:
    short = list(MIN_CHARS_BY_SECTION)
    return {
        "section": {"$nin": list(BLOCKLIST_SECTIONS)},
        "$or": [
            *({"section": name, "char_count": {"$gte": n}} for name, n in MIN_CHARS_BY_SECTION.items()),
            {"section": {"$nin": short}, "char_count": {"$gte": MIN_CHARS}},
        ],
    }


# O que a exportação lê do Mongo: o filtro das seções embedáveis, os campos
# necessários e a ordem (a do índice único de ingestão, então não custa nada).
EMBEDDABLE_QUERY: dict = _embeddable_query()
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


def find_embeddable_marking_vector(coll, arm: Arm):
    """As seções embedáveis, na ordem da exportação, cada uma com `has_vector`:
    se já tem o vetor do braço. A marca vem de uma expressão na projeção, então
    o vetor em si nunca sai do Mongo. A exportação delta e a conferência da
    importação delta leem por aqui."""
    projection = {
        **EXPORT_PROJECTION,
        "has_vector": {"$ne": [{"$type": f"${arm.field}"}, "missing"]},
    }
    return coll.find(EMBEDDABLE_QUERY, projection=projection).sort(EXPORT_SORT)


def is_embeddable(doc: Mapping) -> bool:
    """O mesmo critério de `EMBEDDABLE_QUERY`, para documentos já lidos."""
    return doc["section"] not in BLOCKLIST_SECTIONS and doc["char_count"] >= min_chars(doc["section"])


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


def export_delta(docs: Iterable[Mapping], sink: BinaryIO) -> ExportSummary:
    """A exportação só das seções embedáveis que ainda não têm o vetor do braço
    (`has_vector` falso, ver `find_embeddable_marking_vector`), no mesmo
    formato de `export_batch`."""
    return export_batch((d for d in docs if not d["has_vector"]), sink)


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
    _check_arm(arm, manifest, ids, vectors)
    if manifest.get("input_fingerprint") != current_fingerprint:
        raise BatchRefused(
            "A impressão digital do lote não bate com uma exportação fresca do acervo: "
            f"lote {manifest.get('input_fingerprint')}, acervo {current_fingerprint}."
        )
    return _writes(arm, ids, vectors)


def _check_arm(arm: Arm, manifest: Mapping, ids: Sequence[str], vectors: np.ndarray) -> None:
    """Braço, dimensão e contagem: a conferência que não depende do acervo."""
    if manifest.get("arm") != arm.name:
        raise BatchRefused(f"O manifesto é do braço {manifest.get('arm')!r}, não de {arm.name!r}.")
    if manifest.get("dim") != arm.dim or vectors.ndim != 2 or vectors.shape[1] != arm.dim:
        raise BatchRefused(
            f"Dimensão errada para {arm.name!r} ({arm.dim}): manifesto {manifest.get('dim')}, "
            f"vetores {vectors.shape}."
        )
    if len(vectors) != len(ids):
        raise BatchRefused(f"{len(vectors)} vetores para {len(ids)} identificadores.")


def plan_delta_import(
    arm: Arm,
    manifest: Mapping,
    ids: Sequence[str],
    vectors: np.ndarray,
    docs: Iterable[Mapping],
) -> Iterator[tuple[dict, dict]]:
    """Confere um lote delta contra as seções embedáveis do acervo, marcadas
    com `has_vector` (`find_embeddable_marking_vector`), e devolve as escritas
    `$set` do campo do braço.

    Cada escrita só casa com a seção se ela ainda não tiver o vetor do braço:
    um vetor existente nunca é alterado.

    O delta somado às seções que já têm vetor tem de reproduzir a exportação
    fresca do acervo inteiro: os identificadores do lote são exatamente os das
    embedáveis sem vetor, na ordem da exportação, e a impressão digital bate
    com a exportação delta de agora. Uma seção que ganhou vetor, perdeu,
    entrou ou mudou de texto desde a exportação recusa o lote.
    """
    _check_arm(arm, manifest, ids, vectors)
    embeddable = [d for d in docs if is_embeddable(d)]
    missing = sorted((d for d in embeddable if not d["has_vector"]), key=lambda d: (d["note_id"], d["section_order"]))
    with_vector = len(embeddable) - len(missing)
    if list(ids) != [str(d["_id"]) for d in missing]:
        overlap = len(set(ids) & {str(d["_id"]) for d in embeddable if d["has_vector"]})
        raise BatchRefused(
            f"O delta não fecha com o acervo: {len(ids)} no lote + {with_vector} com vetor, "
            f"mas o acervo tem {len(embeddable)} seções embedáveis ({len(missing)} sem vetor; "
            f"{overlap} do lote já têm vetor de {arm.name!r})."
        )
    current = fingerprint_of_export(missing)
    if manifest.get("input_fingerprint") != current:
        raise BatchRefused(
            "A impressão digital do delta não bate com a exportação delta fresca do acervo: "
            f"lote {manifest.get('input_fingerprint')}, acervo {current}."
        )
    return _writes(arm, ids, vectors, only_missing=True)


def _writes(
    arm: Arm, ids: Sequence[str], vectors: np.ndarray, only_missing: bool = False
) -> Iterator[tuple[dict, dict]]:
    for _id, vec in zip(ids, vectors):
        value = Binary.from_vector(np.asarray(vec, dtype=np.float32).tolist(), BinaryVectorDtype.FLOAT32)
        filt: dict = {"_id": ObjectId(_id)}
        if only_missing:
            filt[arm.field] = {"$exists": False}
        yield filt, {"$set": {arm.field: value}}
