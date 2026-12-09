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

from tcc_rag.arms import MINILM_256, REGISTRY, get_arm
from tcc_rag.batch import (
    BLOCKLIST_SECTIONS,
    EMBEDDABLE_QUERY,
    BatchRefused,
    export_batch,
    export_delta,
    fingerprint_of_export,
    is_embeddable,
    plan_delta_import,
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


class FakeTokenizer:
    """Um token por palavra, mais os dois especiais, cortado na janela — a
    mesma chamada que o codificador faz ao tokenizer do SentenceTransformer."""

    def __call__(self, texts, add_special_tokens=True, truncation=False, max_length=None):
        ids = []
        for t in texts:
            n = len(t.split()) + (2 if add_special_tokens else 0)
            if truncation and max_length is not None:
                n = min(n, max_length)
            ids.append(list(range(n)))
        return {"input_ids": ids}


class FakeModel:
    """Vetor tirado do próprio texto, sem normalizar: um vetor na seção errada
    ou fora de ordem aparece na comparação com `expected_vector`.

    `calls` guarda os textos de cada lote que o modelo embedou de fato."""

    def __init__(self, dim: int, window: int = 256):
        self.dim = dim
        self.window = window
        self.tokenizer = FakeTokenizer()
        self.calls: list[list[str]] = []

    def encode(self, texts, **_kwargs):
        self.calls.append(list(texts))
        return np.stack([self._raw(t) for t in texts]).astype(np.float64)

    def tokens(self, texts) -> list[int]:
        ids = self.tokenizer(texts, truncation=True, max_length=self.window)["input_ids"]
        return [len(i) for i in ids]

    @property
    def encoded(self) -> list[str]:
        return [t for batch in self.calls for t in batch]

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
        section("10-DS-2", 0, "Social History", "short"),  # curta demais
        section("10-DS-2", 2, "Followup Instructions", long_text("b2")),  # blocklist
        section("10-DS-2", 3, "Discharge Medications", long_text("b3 ção")),
    ]


def boundary_corpus() -> list[dict]:
    """Seções no limite de comprimento de cada regra."""
    return [
        section("30-DS-1", 0, "Discharge Diagnosis", "Pneumonia"),
        section("30-DS-1", 1, "Chief Complaint", "SOB"),
        section("30-DS-2", 0, "Chief Complaint", "ab"),
        section("30-DS-2", 1, "Discharge Diagnosis", ""),
        section("30-DS-2", 2, "Social History", "x" * 49),
        section("30-DS-3", 0, "Social History", "x" * 50),
        section("30-DS-3", 1, "Header", "Name: ___ Unit No: ___ Admission Date: ___ Discharge"),
    ]


def mongo_matches(query: dict, doc: dict) -> bool:
    """Avalia em Python os operadores que a consulta de embedáveis usa, como o
    Mongo avaliaria — para conferir que ela e `is_embeddable` não divergem."""
    for key, cond in query.items():
        if key == "$or":
            if not any(mongo_matches(q, doc) for q in cond):
                return False
        elif key == "$and":
            if not all(mongo_matches(q, doc) for q in cond):
                return False
        elif isinstance(cond, dict):
            value = doc.get(key)
            for op, arg in cond.items():
                ok = {
                    "$in": lambda: value in arg,
                    "$nin": lambda: value not in arg,
                    "$gte": lambda: value is not None and value >= arg,
                    "$exists": lambda: (key in doc) == arg,
                }[op]()
                if not ok:
                    return False
        elif doc.get(key) != cond:
            return False
    return True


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

    def test_short_diagnoses_and_chief_complaints_are_embeddable(self):
        # "Pneumonia" no Discharge Diagnosis é a seção mais limpa da nota; as
        # demais seções curtas seguem de fora.
        exported = {json.loads(line)["text"] for line in export_bytes(boundary_corpus())[0].decode().splitlines()}
        self.assertEqual(exported, {"Pneumonia", "SOB", "x" * 50})

    def test_the_mongo_query_applies_the_same_rule(self):
        # find_embeddable filtra no Mongo; export_batch filtra em Python.
        for doc in boundary_corpus() + make_corpus():
            with self.subTest(section=doc["section"], chars=doc["char_count"]):
                self.assertEqual(mongo_matches(EMBEDDABLE_QUERY, doc), is_embeddable(doc))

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


def delta_corpus() -> list[dict]:
    """O acervo depois do novo limite: as seções longas já têm vetor do braço,
    os diagnósticos e queixas curtos que passaram a entrar ainda não."""
    docs = make_corpus() + boundary_corpus()
    for d in docs:
        d["has_vector"] = is_embeddable(d) and d["char_count"] >= 50
    return docs


def texts_of(data: bytes) -> list[str]:
    return [json.loads(line)["text"] for line in data.decode().splitlines()]


class DeltaExportTest(unittest.TestCase):
    def test_exports_only_the_embeddable_sections_without_a_vector(self):
        buf = io.BytesIO()
        summary = export_delta(delta_corpus(), buf)
        self.assertEqual(texts_of(buf.getvalue()), ["Pneumonia", "SOB"])
        self.assertEqual(summary.sections, 2)

    def test_a_corpus_with_every_vector_exports_nothing(self):
        docs = delta_corpus()
        for d in docs:
            d["has_vector"] = True
        buf = io.BytesIO()
        self.assertEqual(export_delta(docs, buf).sections, 0)
        self.assertEqual(buf.getvalue(), b"")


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


class OutOfMemoryModel(FakeModel):
    """Levanta o erro de falta de memória da GPU sempre que o lote, com o
    preenchimento até a seção mais longa dele, passa de `capacity` tokens."""

    def __init__(self, dim: int, capacity: int, window: int = 256):
        super().__init__(dim, window)
        self.capacity = capacity
        self.refused = 0

    def encode(self, texts, **kwargs):
        if len(texts) * max(self.tokens(texts)) > self.capacity:
            self.refused += 1
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return super().encode(texts, **kwargs)


class InterruptedModel(FakeModel):
    """Embeda `batches` lotes e então é interrompido, como um Ctrl+C ou uma
    queda de energia no meio da execução."""

    def __init__(self, dim: int, batches: int, window: int = 256):
        super().__init__(dim, window)
        self.batches = batches

    def encode(self, texts, **kwargs):
        if len(self.calls) == self.batches:
            raise KeyboardInterrupt
        return super().encode(texts, **kwargs)


def varied_corpus(n: int = 40) -> list[dict]:
    """Seções de comprimentos bem diferentes, para que a ordenação e o
    orçamento de tokens façam diferença."""
    rng = random.Random(3)
    words = ["insulin", "troponin", "amputation", "sepsis", "creatinine", "wound", "foot"]
    return [
        section(
            f"20-DS-{i // 4}",
            i % 4,
            "Brief Hospital Course",
            f"s{i}: " + " ".join(rng.choice(words) for _ in range(rng.randint(10, 200))),
        )
        for i in range(n)
    ]


class EncoderRunTest(unittest.TestCase):
    """O codificador na GPU: lotes por orçamento de tokens, recuo por falta de
    memória e retomada por checkpoint — tudo com modelos falsos, sem GPU."""

    spec = encoder.ARMS["MiniLM@256"]

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.docs = varied_corpus()
        self.input = self.tmp / "sections.jsonl"
        with self.input.open("wb") as fh:
            export_batch(self.docs, fh)
        self.texts = [json.loads(line)["text"] for line in self.input.read_text().splitlines()]

    def tearDown(self):
        self._tmp.cleanup()

    def encode(self, model, out="out", **kwargs):
        kwargs.setdefault("token_budget", 600)
        return encoder.encode_arm(
            self.spec, self.input, self.tmp / out, model, device="cuda", device_name="Fake GPU", **kwargs
        )

    def result(self, arm_dir):
        return json.loads((arm_dir / "ids.json").read_text()), np.load(arm_dir / "vectors.npy")

    def reference(self):
        """Uma execução sem interrupção nem falta de memória."""
        return self.result(self.encode(FakeModel(self.spec.dim), out="reference"))

    def assertSameResult(self, arm_dir):
        ids, vectors = self.result(arm_dir)
        ref_ids, ref_vectors = self.reference()
        self.assertEqual(ids, ref_ids)
        np.testing.assert_array_equal(vectors, ref_vectors)

    def test_the_bge_m3_arms_are_in_the_encoder(self):
        self.assertEqual(encoder.ARMS["bge-m3@256"].window, 256)
        self.assertEqual(encoder.ARMS["bge-m3@8192"].window, 8192)
        for name in ("bge-m3@256", "bge-m3@8192"):
            self.assertEqual(encoder.ARMS[name].dim, 1024)

    def test_embeds_the_longest_sections_first(self):
        model = FakeModel(self.spec.dim)
        self.encode(model)
        lengths = model.tokens(model.encoded)
        self.assertEqual(lengths, sorted(lengths, reverse=True))
        self.assertEqual(sorted(model.encoded), sorted(self.texts))

    def test_batches_fit_the_token_budget(self):
        model = FakeModel(self.spec.dim)
        self.encode(model, token_budget=600)
        self.assertGreater(len(model.calls), 1)
        for batch in model.calls:
            with self.subTest(batch=len(batch)):
                padded = len(batch) * max(model.tokens(batch))
                self.assertTrue(padded <= 600 or len(batch) == 1)

    def test_the_output_keeps_the_order_of_the_input(self):
        ids, vectors = self.result(self.encode(FakeModel(self.spec.dim)))
        by_id = {str(d["_id"]): d["text"] for d in self.docs}
        self.assertEqual(ids, [json.loads(line)["id"] for line in self.input.read_text().splitlines()])
        for i, _id in enumerate(ids):
            np.testing.assert_allclose(vectors[i], expected_vector(by_id[_id], self.spec.dim), rtol=1e-5)

    def test_out_of_memory_backs_off_to_smaller_batches_without_losing_work(self):
        model = OutOfMemoryModel(self.spec.dim, capacity=250)
        arm_dir = self.encode(model, token_budget=2000)
        self.assertGreater(model.refused, 0)
        # O que já foi embedado não é embedado de novo.
        self.assertEqual(sorted(model.encoded), sorted(self.texts))
        self.assertSameResult(arm_dir)

    def test_a_section_that_alone_does_not_fit_stops_the_run_and_keeps_the_work(self):
        class Exhausted(FakeModel):
            """A GPU fica sem memória depois de três lotes, nem uma seção cabe."""

            def encode(inner, texts, **kwargs):
                if len(inner.calls) == 3:
                    raise RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB")
                return super().encode(texts, **kwargs)

        tight = Exhausted(self.spec.dim)
        with self.assertRaises(SystemExit) as ctx:
            self.encode(tight, token_budget=600)
        self.assertIn("tokens", str(ctx.exception))
        self.assertEqual(len(tight.calls), 3)
        self.assertFalse((self.tmp / "out" / self.spec.name / "manifest.json").exists())
        done = len(tight.encoded)
        # Numa GPU com mais memória, retoma e não refaz o que a primeira fez.
        roomy = FakeModel(self.spec.dim)
        arm_dir = self.encode(roomy)
        self.assertEqual(len(roomy.encoded), len(self.texts) - done)
        self.assertSameResult(arm_dir)

    def test_a_resumed_run_keeps_the_smaller_budget_of_a_back_off(self):
        # Recua, e é interrompido antes de o lote menor terminar: a retomada
        # não pode voltar ao orçamento que já faltou memória.
        class BackOffThenStop(FakeModel):
            def encode(inner, texts, **kwargs):
                if len(inner.calls) == 2:
                    if not getattr(inner, "backed_off", False):
                        inner.backed_off = True
                        raise RuntimeError("CUDA out of memory. Tried to allocate 1.00 GiB")
                    raise KeyboardInterrupt
                return super().encode(texts, **kwargs)

        with self.assertRaises(KeyboardInterrupt):
            self.encode(BackOffThenStop(self.spec.dim), token_budget=2000, checkpoint_every=10_000)
        roomy = FakeModel(self.spec.dim)
        arm_dir = self.encode(roomy, token_budget=2000)
        first = roomy.calls[0]
        self.assertLess(len(first) * max(roomy.tokens(first)), 2000 // 2 + 1)
        manifest = json.loads((arm_dir / "manifest.json").read_text())
        self.assertLess(manifest["final_token_budget"], manifest["token_budget"])
        self.assertSameResult(arm_dir)

    def test_a_cuda_error_is_not_taken_for_a_recoverable_out_of_memory(self):
        # "CUDA error: out of memory" inutiliza o contexto: repetir não adianta.
        class Broken(FakeModel):
            def encode(inner, texts, **kwargs):
                inner.calls.append(list(texts))
                raise RuntimeError("CUDA error: out of memory")

        model = Broken(self.spec.dim)
        with self.assertRaises(RuntimeError):
            self.encode(model)
        self.assertEqual(len(model.calls), 1)

    def test_an_interrupted_run_resumes_where_it_stopped(self):
        first = InterruptedModel(self.spec.dim, batches=3)
        with self.assertRaises(KeyboardInterrupt):
            self.encode(first, checkpoint_every=1)
        self.assertFalse((self.tmp / "out" / self.spec.name / "manifest.json").exists())
        second = FakeModel(self.spec.dim)
        arm_dir = self.encode(second, checkpoint_every=1)
        self.assertEqual(set(first.encoded) & set(second.encoded), set())
        self.assertEqual(sorted(first.encoded + second.encoded), sorted(self.texts))
        self.assertSameResult(arm_dir)

    def test_checkpoints_are_written_during_the_run(self):
        # Uma queda de energia não passa pelo tratamento de exceção: o que
        # conta é o que já estava em disco quando ela veio.
        seen: list[int] = []

        class Watching(FakeModel):
            def encode(inner, texts, **kwargs):
                seen.append(len(list(ckpt.glob("*.npy"))) if ckpt.exists() else 0)
                return super().encode(texts, **kwargs)

        ckpt = self.tmp / "out" / self.spec.name / "checkpoint"
        self.encode(Watching(self.spec.dim), checkpoint_every=1)
        self.assertEqual(seen[0], 0)
        self.assertGreater(seen[-1], 0)

    def test_a_finished_run_leaves_no_checkpoint(self):
        arm_dir = self.encode(FakeModel(self.spec.dim), checkpoint_every=1)
        self.assertEqual(sorted(p.name for p in arm_dir.iterdir()), ["ids.json", "manifest.json", "vectors.npy"])

    def test_a_checkpoint_of_another_input_is_not_reused(self):
        with self.assertRaises(KeyboardInterrupt):
            self.encode(InterruptedModel(self.spec.dim, batches=3), checkpoint_every=1)
        self.docs[0]["text"] += " edited"
        with self.input.open("wb") as fh:
            export_batch(self.docs, fh)
        self.texts = [json.loads(line)["text"] for line in self.input.read_text().splitlines()]
        model = FakeModel(self.spec.dim)
        arm_dir = self.encode(model)
        self.assertEqual(sorted(model.encoded), sorted(self.texts))
        self.assertSameResult(arm_dir)

    def test_a_finished_arm_is_not_encoded_again(self):
        arm_dir = self.encode(FakeModel(self.spec.dim))
        before = (arm_dir / "manifest.json").read_text()
        again = FakeModel(self.spec.dim)
        self.encode(again)
        self.assertEqual(again.calls, [])
        self.assertEqual((arm_dir / "manifest.json").read_text(), before)

    def test_the_manifest_names_the_gpu(self):
        arm_dir = self.encode(FakeModel(self.spec.dim))
        manifest = json.loads((arm_dir / "manifest.json").read_text())
        self.assertEqual(manifest["device"], "cuda")
        self.assertEqual(manifest["device_name"], "Fake GPU")
        self.assertEqual(manifest["token_budget"], 600)


class BenchmarkTest(unittest.TestCase):
    spec = encoder.ARMS["MiniLM@256"]

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.input = self.tmp / "sections.jsonl"
        with self.input.open("wb") as fh:
            export_batch(varied_corpus(500), fh)

    def tearDown(self):
        self._tmp.cleanup()

    def test_embeds_200_sections_and_estimates_the_whole_run(self):
        model = FakeModel(self.spec.dim)
        bench = encoder.benchmark_arm(self.spec, self.input, model, token_budget=2000)
        self.assertEqual(bench.sections, 200)
        self.assertEqual(bench.total_sections, 500)
        self.assertGreater(bench.sections_per_second, 0)
        self.assertAlmostEqual(bench.estimated_seconds, 500 / bench.sections_per_second)
        self.assertLessEqual(len(set(model.encoded)), 200 + len(model.calls[0]))

    def test_the_sample_spans_the_whole_input(self):
        # As primeiras 200 linhas são as primeiras notas; a vazão depende do
        # comprimento, e o comprimento varia ao longo do arquivo.
        model = FakeModel(self.spec.dim)
        bench = encoder.benchmark_arm(self.spec, self.input, model, token_budget=2000)
        lines = self.input.read_text().splitlines()
        last = json.loads(lines[-1])["text"]
        self.assertIn(last, model.encoded)
        self.assertEqual(bench.sections, 200)

    def test_writes_no_output(self):
        encoder.benchmark_arm(self.spec, self.input, FakeModel(self.spec.dim), token_budget=2000)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["sections.jsonl"])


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


class DeltaCycle:
    """O ciclo delta em disco temporário: exporta as seções sem vetor, codifica
    com o modelo falso e lê de volta o que o notebook importaria."""

    def __init__(self, tmp: Path, docs: list[dict], arm_name: str = "MiniLM@256"):
        self.docs = docs
        self.input = tmp / "delta.jsonl"
        with self.input.open("wb") as fh:
            self.summary = export_delta(docs, fh)
        spec = encoder.ARMS[arm_name]
        out = encoder.encode_arm(spec, self.input, tmp / "out", FakeModel(spec.dim), device="cpu", device_name="cpu")
        self.manifest = json.loads((out / "manifest.json").read_text())
        self.ids = json.loads((out / "ids.json").read_text())
        self.vectors = np.load(out / "vectors.npy")

    def plan(self, arm=MINILM_256, **overrides):
        args = dict(manifest=self.manifest, ids=self.ids, vectors=self.vectors, docs=self.docs)
        args.update(overrides)
        return plan_delta_import(arm, **args)

    def writes(self, arm=MINILM_256, **overrides):
        return list(self.plan(arm, **overrides))


class DeltaImportTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cycle = DeltaCycle(Path(self._tmp.name), delta_corpus())

    def tearDown(self):
        self._tmp.cleanup()

    def test_writes_the_vector_of_each_short_section_and_only_of_those(self):
        writes = self.cycle.writes()
        by_id = {d["_id"]: d["text"] for d in self.cycle.docs}
        self.assertEqual(sorted(by_id[f["_id"]] for f, _ in writes), ["Pneumonia", "SOB"])
        for filt, update in writes:
            vec = np.array(update["$set"][MINILM_256.field].as_vector().data, dtype=np.float32)
            np.testing.assert_allclose(vec, expected_vector(by_id[filt["_id"]], 384), rtol=1e-6)

    def test_a_write_never_replaces_a_vector_already_there(self):
        # Mesmo que a seção ganhe vetor entre a conferência e a escrita.
        for filt, update in self.cycle.writes():
            self.assertEqual(filt[MINILM_256.field], {"$exists": False})
            self.assertEqual(set(update["$set"]), {MINILM_256.field})

    def assertRefused(self, **overrides):
        with self.assertRaises(BatchRefused):
            self.cycle.plan(**overrides)

    def test_refuses_a_manifest_that_names_another_arm(self):
        self.assertRefused(arm=get_arm("bge-m3@256"))
        self.assertRefused(manifest={**self.cycle.manifest, "arm": "bge-m3@8192"})

    def test_refuses_a_dimension_that_does_not_match_the_arm(self):
        self.assertRefused(vectors=self.cycle.vectors[:, :100])
        self.assertRefused(manifest={**self.cycle.manifest, "dim": 1024})

    def test_refuses_a_count_mismatch_between_vectors_and_ids(self):
        self.assertRefused(vectors=self.cycle.vectors[:1])

    def corpus_with(self, change) -> list[dict]:
        docs = [dict(d) for d in self.cycle.docs]
        change(docs)
        return docs

    def test_refuses_when_a_section_of_the_delta_changed_text(self):
        def edit(docs):
            pneumonia = next(d for d in docs if d["text"] == "Pneumonia")
            pneumonia["text"] = "Aspiration pneumonia"
            pneumonia["char_count"] = len(pneumonia["text"])

        self.assertRefused(docs=self.corpus_with(edit))

    def test_refuses_a_delta_with_a_section_that_already_has_a_vector(self):
        def vectored(docs):
            next(d for d in docs if d["text"] == "SOB")["has_vector"] = True

        self.assertRefused(docs=self.corpus_with(vectored))

    def test_refuses_when_an_embeddable_section_without_vector_is_left_out(self):
        self.assertRefused(docs=self.corpus_with(lambda docs: docs.append(
            {**section("40-DS-1", 0, "Chief Complaint", "Fever"), "has_vector": False}
        )))


if __name__ == "__main__":
    unittest.main()
