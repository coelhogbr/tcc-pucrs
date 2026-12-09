"""Testes do recorte de notas (`tcc_rag.cuts`).

O recorte de 1k só reproduz a linha de base publicada se trouxer exatamente as
notas que a ingestão com `--limit 1000` produziu: as primeiras linhas do arquivo
de discharge, na ordem do arquivo. Aqui o arquivo é sintético e pequeno — sem
dataset, Mongo nem rede.
"""

import csv
import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path

from tcc_rag.cuts import FULL, Cut, first_notes_cut, iter_discharge_rows

_COLUMNS = ["note_id", "subject_id", "hadm_id", "note_type", "note_seq", "charttime", "storetime", "text"]


def write_discharge(path: Path, rows: list[dict]) -> None:
    """Um discharge.csv.gz com as colunas do MIMIC-IV-Note."""
    with gzip.open(path, mode="wt", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in _COLUMNS})


def note(note_id: str, text: str = "Chief Complaint:\nchest pain") -> dict:
    return {"note_id": note_id, "subject_id": note_id.split("-")[0], "note_type": "DS", "text": text}


class DischargeFileTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "discharge.csv.gz"

    def test_first_notes_follow_file_order_not_sorted_order(self):
        # O arquivo não está em ordem de note_id: o recorte segue a ingestão.
        write_discharge(self.path, [note("3-DS-1"), note("1-DS-9"), note("2-DS-5"), note("0-DS-1")])

        cut = first_notes_cut(self.path, 3)

        self.assertEqual(cut.note_ids, ("3-DS-1", "1-DS-9", "2-DS-5"))

    def test_same_file_gives_same_cut(self):
        write_discharge(self.path, [note(f"{i}-DS-1") for i in range(10)])

        self.assertEqual(first_notes_cut(self.path, 5), first_notes_cut(self.path, 5))

    def test_limit_counts_rows_like_the_ingestion(self):
        # A ingestão para depois de `limit` linhas; uma nota repetida conta duas
        # vezes lá, então conta duas vezes aqui, e sai uma vez só no recorte.
        write_discharge(self.path, [note("a-DS-1"), note("a-DS-1"), note("b-DS-1"), note("c-DS-1")])

        cut = first_notes_cut(self.path, 3)

        self.assertEqual(cut.note_ids, ("a-DS-1", "b-DS-1"))

    def test_limit_beyond_the_file_takes_every_note(self):
        write_discharge(self.path, [note("a-DS-1"), note("b-DS-1")])

        self.assertEqual(first_notes_cut(self.path, 1000).note_ids, ("a-DS-1", "b-DS-1"))

    def test_multiline_note_text_does_not_break_rows(self):
        long_text = "Chief Complaint:\n" + "x, \"quoted\"\n" * 50_000
        write_discharge(self.path, [note("a-DS-1", long_text), note("b-DS-1")])

        rows = list(iter_discharge_rows(self.path))

        self.assertEqual([r["note_id"] for r in rows], ["a-DS-1", "b-DS-1"])
        self.assertEqual(rows[0]["text"], long_text)

    def test_cut_is_named_by_its_size_and_records_its_source(self):
        write_discharge(self.path, [note(f"{i}-DS-1") for i in range(3)])

        described = first_notes_cut(self.path, 1000).describe()

        self.assertEqual(described["name"], "first-1000")
        self.assertEqual(described["notes"], 3)
        self.assertIn("discharge.csv.gz", described["source"])
        self.assertIn("1000", described["source"])

    def test_non_positive_limit_is_refused(self):
        write_discharge(self.path, [note("a-DS-1")])

        with self.assertRaises(ValueError):
            first_notes_cut(self.path, 0)


class CutDescriptionTest(unittest.TestCase):
    def test_note_list_hash_pins_the_exact_notes(self):
        cut = Cut(name="x", note_ids=("a", "b"), source="s")

        expected = hashlib.sha256(b"a\nb").hexdigest()
        self.assertEqual(cut.describe()["note_ids_sha256"], f"sha256:{expected}")

    def test_different_notes_give_different_hashes(self):
        a = Cut(name="x", note_ids=("a", "b"), source="s").describe()["note_ids_sha256"]
        b = Cut(name="x", note_ids=("a", "c"), source="s").describe()["note_ids_sha256"]

        self.assertNotEqual(a, b)

    def test_full_corpus_has_no_note_list(self):
        described = FULL.describe()

        self.assertIsNone(FULL.note_ids)
        self.assertIsNone(described["notes"])
        self.assertIsNone(described["note_ids_sha256"])


if __name__ == "__main__":
    unittest.main()
