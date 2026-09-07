"""Ingere as N primeiras notas de discharge.csv.gz no MongoDB,
quebrando cada nota em secoes clinicas.

Uso:
    python scripts/ingest_discharge.py [--limit 100] [--drop]

Cada documento na collection 'notes' representa UMA secao de UMA nota.
A combinacao (note_id, section_order) e unica.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import sys
from datetime import datetime
from pathlib import Path

# Adiciona src/ ao path para importar tcc_rag.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402
from pymongo import ASCENDING, MongoClient  # noqa: E402
from pymongo.errors import BulkWriteError  # noqa: E402
from tqdm import tqdm  # noqa: E402

from tcc_rag.sections import parse_sections  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, default=100, help="Numero de notas a ingerir (default: 100).")
    p.add_argument(
        "--drop",
        action="store_true",
        help="Dropa a collection 'notes' antes de inserir. Util para re-rodar limpo.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Tamanho do batch de insert_many (default: 500).",
    )
    return p.parse_args()


def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def main() -> int:
    args = parse_args()
    load_dotenv()

    notes_dir = Path(os.environ.get("MIMIC_NOTES_DIR", "./dataset/mimic-iv-note/2.2/note"))
    discharge_path = notes_dir / "discharge.csv.gz"
    if not discharge_path.exists():
        print(f"[X] Nao encontrei {discharge_path}", file=sys.stderr)
        return 1

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")

    print(f"[*] Mongo : {uri}")
    print(f"[*] DB    : {db_name}")
    print(f"[*] Fonte : {discharge_path}")
    print(f"[*] Limite: {args.limit} notas")

    client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=5_000)
    db = client[db_name]
    coll = db["notes"]

    if args.drop:
        print("[*] Dropando collection 'notes' (--drop)...")
        coll.drop()

    # Indices para retrieval e idempotencia.
    coll.create_index(
        [("note_id", ASCENDING), ("section_order", ASCENDING)],
        unique=True,
        name="note_id_section_order",
    )
    coll.create_index([("subject_id", ASCENDING)])
    coll.create_index([("hadm_id", ASCENDING)])
    coll.create_index([("section", ASCENDING)])

    csv.field_size_limit(10_000_000)

    notes_seen = 0
    sections_total = 0
    batch: list[dict] = []

    with gzip.open(discharge_path, mode="rt", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        with tqdm(total=args.limit, desc="notas") as pbar:
            for row in reader:
                if notes_seen >= args.limit:
                    break

                note_id = row["note_id"]
                subject_id = int(row["subject_id"]) if row.get("subject_id") else None
                hadm_id = int(row["hadm_id"]) if row.get("hadm_id") else None
                note_type = row.get("note_type")
                note_seq = int(row["note_seq"]) if row.get("note_seq") else None
                charttime = parse_dt(row.get("charttime"))
                storetime = parse_dt(row.get("storetime"))
                text = row.get("text") or ""

                for section in parse_sections(text):
                    batch.append(
                        {
                            "note_id": note_id,
                            "subject_id": subject_id,
                            "hadm_id": hadm_id,
                            "note_type": note_type,
                            "note_seq": note_seq,
                            "charttime": charttime,
                            "storetime": storetime,
                            "section": section.name,
                            "section_order": section.order,
                            "text": section.text,
                            "char_count": section.char_count,
                        }
                    )

                notes_seen += 1
                pbar.update(1)

                if len(batch) >= args.batch_size:
                    sections_total += flush(coll, batch)

    if batch:
        sections_total += flush(coll, batch)

    print(f"\n[OK] {notes_seen} notas processadas, {sections_total} secoes inseridas.")

    # Sanidade: estatisticas rapidas no Mongo.
    total = coll.count_documents({})
    distinct_notes = len(coll.distinct("note_id"))
    distinct_sections = sorted(coll.distinct("section"))
    print(f"[OK] collection 'notes' agora tem {total} docs ({distinct_notes} notes_id distintos).")
    print(f"[OK] secoes vistas: {distinct_sections}")
    return 0


def flush(coll, batch: list[dict]) -> int:
    """Insere o batch e retorna quantos foram inseridos (lida com duplicados)."""
    try:
        result = coll.insert_many(batch, ordered=False)
        inserted = len(result.inserted_ids)
    except BulkWriteError as exc:
        # Conflitos de unique index nao sao fatais (re-execucao sem --drop).
        inserted = exc.details.get("nInserted", 0)
        n_dup = sum(1 for e in exc.details.get("writeErrors", []) if e.get("code") == 11000)
        if n_dup:
            print(f"[!] {n_dup} duplicados ignorados (re-execucao? use --drop pra zerar)")
    batch.clear()
    return inserted


if __name__ == "__main__":
    sys.exit(main())
