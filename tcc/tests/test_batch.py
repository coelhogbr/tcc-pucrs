"""Testes do ciclo do lote: exportar → codificar → montar as escritas de importação.

O lote é a travessia entre o notebook e o desktop (ADR-0003). O que o
pesquisador perceberia se quebrasse: um vetor na seção errada, um braço
gravando no campo de outro, um lote pela metade ou velho aceito em silêncio.
O ciclo roda inteiro aqui com um modelo falso injetado no codificador —
sem Mongo, rede, GPU nem download de modelo.
"""

import ast
import hashlib
import importlib.util
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from bson import ObjectId
from bson.binary import Binary, BinaryVectorDtype

from tcc_rag.arms import LEGACY, MINILM_256, REGISTRY, get_arm
from tcc_rag.batch import (
    BLOCKLIST_SECTIONS,
    EMBEDDABLE_QUERY,
    MIN_CHARS,
    BatchRefused,
    export_batch,
    fingerprint_of_export,
    plan_import,
)

_ENCODER_PATH = Path(__file__).resolve().parent.parent / "scripts" / "encode_batch.py"


def load_encoder():
    """O codificador é um arquivo solto (roda por `uv run` no desktop), não um
    módulo do pacote: entra pelo caminho."""
    spec = importlib.util.spec_from_file_location("encode_batch", _ENCODER_PATH)
    module = importlib.util.module_from_spec(spec)
    # O dataclass resolve as anotações pelo módulo em sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


encoder = load_encoder()


class FakeModel:
    """Vetor tirado do próprio texto, sem normalizar: um vetor na seção errada
    ou fora de ordem aparece na comparação com `expected_vector`."""

    def __init__(self, dim: int):
        self.dim = dim

    def encode(self, texts, **_kwargs):
        return np.stack([self._raw(t) for t in texts]).astype(np.float64)

    def _raw(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
        return np.random.default_rng(seed).normal(size=self.dim) * 3.0


def expected_vector(text: str, dim: int) -> np.ndarray:
    raw = FakeModel(dim)._raw(text)
    return (raw / np.linalg.norm(raw)).astype(np.float32)


def section(note_id: str, order: int, name: str, text: str) -> dict:
    return {
        "_id": ObjectId(),
        "note_id": note_id,
        "section_order": order,
        "section": name,
        "text": text,
        "char_count": len(text),
    }


def long_text(tag: str) -> str:
    return f"{tag}: " + "patient admitted with chest pain, troponin negative. " * 2


def make_corpus() -> list[dict]:
    return [
        section("10-DS-2", 1, "Brief Hospital Course", long_text("b1")),
        section("10-DS-1", 2, "Discharge Diagnosis", long_text("a2")),
        section("10-DS-1", 0, "Header", long_text("a0 header")),  # blocklist
        section("10-DS-1", 1, "History of Present Illness", long_text("a1")),
        section("10-DS-2", 0, "Chief Complaint", "short"),  # curta demais
        section("10-DS-2", 2, "Followup Instructions", long_text("b2")),  # blocklist
        section("10-DS-2", 3, "Discharge Medications", long_text("b3 ção")),
    ]


def export_bytes(docs) -> tuple[bytes, object]:
    buf = io.BytesIO()
    summary = export_batch(docs, buf)
    return buf.getvalue(), summary


class Cycle:
    """Um ciclo inteiro, em disco temporário: exporta, codifica com o modelo
    falso e lê de volta o que o notebook importaria."""

    def __init__(self, tmp: Path, docs: list[dict], arm_name: str = "MiniLM@256"):
        self.docs = docs
        self.input = tmp / "sections.jsonl"
        with self.input.open("wb") as fh:
            self.summary = export_batch(docs, fh)
        spec = encoder.ARMS[arm_name]
        self.out = encoder.encode_arm(
            spec, self.input, tmp / "out", FakeModel(spec.dim), device="cpu", device_name="cpu"
        )
        self.manifest = json.loads((self.out / "manifest.json").read_text())
        self.ids = json.loads((self.out / "ids.json").read_text())
        self.vectors = np.load(self.out / "vectors.npy")

    def plan(self, arm=MINILM_256, **overrides):
        args = dict(
            manifest=self.manifest,
            ids=self.ids,
            vectors=self.vectors,
            current_fingerprint=fingerprint_of_export(self.docs),
        )
        args.update(overrides)
        return plan_import(arm, **args)

    def writes(self, arm=MINILM_256, **overrides):
        return list(self.plan(arm, **overrides))


def docs_from_export(data: bytes) -> list[dict]:
    """Reconstrói documentos a partir de uma exportação (para conferir que o
    hash de uma exportação fresca bate com o do arquivo)."""
    docs = []
    for order, line in enumerate(data.decode().splitlines()):
        row = json.loads(line)
        docs.append(
            {
                "_id": ObjectId(row["id"]),
                "note_id": "n",
                "section_order": order,
                "section": "Brief Hospital Course",
                "text": row["text"],
                "char_count": len(row["text"]),
            }
        )
    return docs


class ExportTest(unittest.TestCase):
    def test_applies_the_blocklist_and_the_minimum_length(self):
        data, summary = export_bytes(make_corpus())
        rows = [json.loads(line) for line in data.decode().splitlines()]
        texts = [r["text"] for r in rows]
        self.assertEqual(summary.sections, 4)
        self.assertEqual(len(rows), 4)
        self.assertFalse(any(t.startswith(("a0", "b2")) for t in texts))
        self.assertNotIn("short", texts)
        self.assertIn("Header", BLOCKLIST_SECTIONS)
        self.assertEqual(MIN_CHARS, 50)

    def test_the_mongo_query_applies_the_same_rule(self):
        # embed_notes e a exportação filtram no Mongo; export_batch filtra em Python.
        self.assertEqual(
            EMBEDDABLE_QUERY,
            {"section": {"$nin": list(BLOCKLIST_SECTIONS)}, "char_count": {"$gte": MIN_CHARS}},
        )

    def test_orders_by_note_then_by_section_order(self):
        data, _ = export_bytes(make_corpus())
        tags = [json.loads(line)["text"].split(":")[0] for line in data.decode().splitlines()]
        self.assertEqual(tags, ["a1", "a2", "b1", "b3 ção"])

    def test_each_line_carries_only_the_identifier_and_the_text(self):
        docs = make_corpus()
        data, _ = export_bytes(docs)
        first = json.loads(data.decode().splitlines()[0])
        self.assertEqual(set(first), {"id", "text"})
        self.assertEqual(first["id"], str(docs[3]["_id"]))

    def test_the_same_corpus_in_any_order_exports_the_same_bytes(self):
        docs = make_corpus()
        shuffled = docs[:]
        random.Random(7).shuffle(shuffled)
        a, sa = export_bytes(docs)
        b, sb = export_bytes(shuffled)
        self.assertEqual(a, b)
        self.assertEqual(sa.fingerprint, sb.fingerprint)

    def test_summary_reports_size_and_the_fingerprint_of_the_bytes(self):
        data, summary = export_bytes(make_corpus())
        self.assertEqual(summary.size_bytes, len(data))
        self.assertEqual(summary.fingerprint, "sha256:" + hashlib.sha256(data).hexdigest())
        self.assertEqual(fingerprint_of_export(docs_from_export(data)), summary.fingerprint)

    def test_a_changed_section_changes_the_fingerprint(self):
        docs = make_corpus()
        before = fingerprint_of_export(docs)
        docs[0]["text"] += " edited"
        self.assertNotEqual(fingerprint_of_export(docs), before)


class EncoderTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_writes_normalized_float32_vectors_in_the_order_of_the_ids(self):
        c = Cycle(self.tmp, make_corpus())
        self.assertEqual(c.vectors.dtype, np.float32)
        self.assertEqual(c.vectors.shape, (4, 384))
        np.testing.assert_allclose(np.linalg.norm(c.vectors, axis=1), 1.0, rtol=1e-5)
        by_id = {str(d["_id"]): d["text"] for d in c.docs}
        for i, _id in enumerate(c.ids):
            np.testing.assert_allclose(c.vectors[i], expected_vector(by_id[_id], 384), rtol=1e-5)

    def test_manifest_describes_the_run(self):
        c = Cycle(self.tmp, make_corpus())
        m = c.manifest
        self.assertEqual(m["arm"], "MiniLM@256")
        self.assertEqual(m["model"], MINILM_256.model)
        self.assertEqual(m["revision"], MINILM_256.revision)
        self.assertEqual(m["window"], 256)
        self.assertEqual(m["dim"], 384)
        self.assertEqual(m["normalization"], "l2")
        self.assertEqual(m["dtype"], "float32")
        self.assertEqual(m["device"], "cpu")
        self.assertEqual(m["sections"], 4)
        self.assertEqual(m["input_fingerprint"], c.summary.fingerprint)
        self.assertLessEqual({"numpy", "torch", "transformers", "sentence-transformers"}, set(m["libraries"]))
        self.assertLessEqual(m["started_at"], m["finished_at"])

    def test_the_output_carries_no_clinical_text(self):
        c = Cycle(self.tmp, make_corpus())
        for path in c.out.iterdir():
            blob = path.read_bytes()
            for d in c.docs:
                with self.subTest(file=path.name, note=d["note_id"], order=d["section_order"]):
                    self.assertNotIn(d["text"][:20].encode(), blob)

    def test_refuses_to_run_without_cuda_unless_told_to_use_the_cpu(self):
        with self.assertRaises(SystemExit):
            encoder.pick_device(cpu=False, cuda_available=False)
        self.assertEqual(encoder.pick_device(cpu=True, cuda_available=False), "cpu")
        self.assertEqual(encoder.pick_device(cpu=False, cuda_available=True), "cuda")

    def test_the_encoder_arms_match_the_registry(self):
        # O codificador não pode importar o registro; esta é a amarra entre os dois.
        for name, spec in encoder.ARMS.items():
            with self.subTest(arm=name):
                arm = get_arm(name)
                self.assertEqual(
                    (spec.model, spec.revision, spec.window, spec.dim),
                    (arm.model, arm.revision, arm.window, arm.dim),
                )
        self.assertNotIn(LEGACY.name, encoder.ARMS)
        self.assertIn("MiniLM@256", encoder.ARMS)
        self.assertLessEqual(set(encoder.ARMS), set(REGISTRY))

    def test_the_encoder_is_self_contained(self):
        source = _ENCODER_PATH.read_text()
        self.assertIn("# /// script", source)
        imported = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("tcc_rag", imported)


class ImportTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cycle = Cycle(Path(self._tmp.name), make_corpus())

    def tearDown(self):
        self._tmp.cleanup()

    def test_each_identifier_gets_the_vector_of_its_own_text(self):
        writes = self.cycle.writes()
        by_id = {d["_id"]: d["text"] for d in self.cycle.docs}
        self.assertEqual(len(writes), 4)
        for filt, update in writes:
            vec = np.array(update["$set"][MINILM_256.field].as_vector().data, dtype=np.float32)
            np.testing.assert_allclose(vec, expected_vector(by_id[filt["_id"]], 384), rtol=1e-6)

    def test_writes_target_only_the_field_of_the_requested_arm(self):
        for filt, update in self.cycle.writes():
            self.assertEqual(set(filt), {"_id"})
            self.assertEqual(set(update), {"$set"})
            self.assertEqual(set(update["$set"]), {MINILM_256.field})
            self.assertNotEqual(MINILM_256.field, LEGACY.field)

    def test_vectors_are_float32_binary_vectors_of_the_arm_dimension(self):
        for _, update in self.cycle.writes():
            value = update["$set"][MINILM_256.field]
            self.assertIsInstance(value, Binary)
            vector = value.as_vector()
            self.assertEqual(vector.dtype, BinaryVectorDtype.FLOAT32)
            self.assertEqual(len(vector.data), MINILM_256.dim)

    def test_importing_the_same_batch_twice_produces_the_same_writes(self):
        self.assertEqual(self.cycle.writes(), self.cycle.writes())

    def assertRefused(self, **overrides):
        # A recusa tem de sair da própria chamada, sem consumir escrita nenhuma:
        # o script grava em blocos, e uma conferência preguiçosa deixaria os
        # blocos anteriores a ela já gravados.
        with self.assertRaises(BatchRefused):
            self.cycle.plan(**overrides)

    def test_refuses_a_manifest_that_names_another_arm(self):
        self.assertRefused(arm=get_arm("bge-m3@256"))
        self.assertRefused(manifest={**self.cycle.manifest, "arm": "bge-m3@8192"})

    def test_refuses_a_dimension_that_does_not_match_the_arm(self):
        self.assertRefused(vectors=self.cycle.vectors[:, :100])
        self.assertRefused(manifest={**self.cycle.manifest, "dim": 1024})

    def test_refuses_a_count_mismatch_between_vectors_and_ids(self):
        self.assertRefused(vectors=self.cycle.vectors[:3])
        self.assertRefused(ids=self.cycle.ids[:3])

    def test_refuses_a_stale_fingerprint(self):
        docs = make_corpus()
        docs[0]["text"] += " edited"
        self.assertRefused(current_fingerprint=fingerprint_of_export(docs))

    def test_refuses_to_write_into_the_legacy_field(self):
        self.assertRefused(arm=LEGACY, manifest={**self.cycle.manifest, "arm": LEGACY.name})


if __name__ == "__main__":
    unittest.main()
