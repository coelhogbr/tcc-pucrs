"""Testes do registro de braços (`tcc_rag.arms`).

O que importa para o banco: cada braço mora em campo e índice próprios, e
nenhum par de braços pode colidir — um braço gravando no campo do outro
destruiria a linha de base do A/B (ADR-0003). Sem Mongo, rede nem GPU.

As dimensões esperadas por modelo são locais ao teste, e não lidas do registro:
um teste não pode se apoiar no valor que ele verifica.
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path

from tcc_rag.arms import (
    ARMS,
    Arm,
    get_arm,
    make_registry,
    resolve_arm,
    vector_index_definition,
)

# Dimensão do vetor denso de cada modelo, pelo cartão do modelo no Hugging Face.
_KNOWN_DIMS = {
    "sentence-transformers/all-MiniLM-L6-v2": 384,
    "BAAI/bge-m3": 1024,
}


def make_arm(name: str, **overrides) -> Arm:
    """Um braço qualquer; os testes só mudam o que interessa a eles."""
    attrs = dict(name=name, model="some/model", revision="abc123", window=256, dim=384)
    attrs.update(overrides)
    return Arm(**attrs)


class RegistryContentsTest(unittest.TestCase):
    def test_names_fields_and_indexes_are_unique_across_arms(self):
        for attr in ("name", "field", "index"):
            with self.subTest(attr=attr):
                values = [getattr(a, attr) for a in ARMS]
                self.assertEqual(len(values), len(set(values)))

    def test_every_arm_has_the_dimension_of_its_model(self):
        for a in ARMS:
            with self.subTest(arm=a.name):
                self.assertEqual(a.dim, _KNOWN_DIMS[a.model])

    def test_every_arm_pins_a_model_revision(self):
        for a in ARMS:
            with self.subTest(arm=a.name):
                self.assertTrue(a.revision)

    def test_the_three_ab_arms_are_registered(self):
        names = {a.name for a in ARMS}
        self.assertLessEqual({"MiniLM@256", "bge-m3@256", "bge-m3@8192"}, names)

    def test_the_legacy_arm_is_gone(self):
        # O legado saiu do registro depois que o MiniLM@256 regerado reproduziu os
        # números publicados (ADR-0003); nenhum braço volta a apontar para o campo
        # e o índice dele.
        self.assertNotIn("legacy", {a.name for a in ARMS})
        for a in ARMS:
            with self.subTest(arm=a.name):
                self.assertNotEqual(a.field, "embedding")
                self.assertNotEqual(a.index, "notes_vector_index")


class DerivedNamesTest(unittest.TestCase):
    def test_field_and_index_derive_from_the_arm_name(self):
        a = make_arm("bge-m3@8192")
        self.assertIn("bge_m3_8192", a.field)
        self.assertIn("bge_m3_8192", a.index)

    def test_same_model_with_different_windows_gets_different_fields(self):
        short, long_ = make_arm("bge-m3@256"), make_arm("bge-m3@8192")
        self.assertNotEqual(short.field, long_.field)
        self.assertNotEqual(short.index, long_.index)

    def test_field_and_index_cannot_be_chosen_by_hand(self):
        # Só o nome decide onde o vetor mora: não há como apontar dois braços
        # para o mesmo campo sem que os nomes colidam no registro.
        with self.assertRaises(TypeError):
            make_arm("a@256", field="embedding")
        with self.assertRaises(TypeError):
            make_arm("a@256", index="idx")

    def test_derived_field_is_a_valid_mongo_field_name(self):
        a = make_arm("MiniLM@256")
        self.assertNotIn(".", a.field)
        self.assertFalse(a.field.startswith("$"))


class RegistryValidationTest(unittest.TestCase):
    def test_rejects_two_arms_with_the_same_name(self):
        with self.assertRaises(ValueError):
            make_registry([make_arm("x@256"), make_arm("x@256", dim=1024)])

    def test_rejects_names_that_collapse_to_the_same_field(self):
        # "bge-m3@256" e "bge_m3@256" viram o mesmo slug: colidiriam no banco.
        with self.assertRaises(ValueError):
            make_registry([make_arm("bge-m3@256"), make_arm("bge_m3@256")])

    def test_rejects_a_non_positive_dimension_or_window(self):
        for overrides in ({"dim": 0}, {"window": 0}):
            with self.subTest(**overrides), self.assertRaises(ValueError):
                make_registry([make_arm("a@256", **overrides)])


class LookupTest(unittest.TestCase):
    def test_get_arm_finds_a_registered_arm_by_name(self):
        self.assertEqual(get_arm("MiniLM@256").name, "MiniLM@256")

    def test_get_arm_names_the_valid_arms_when_the_name_is_unknown(self):
        with self.assertRaises(KeyError) as ctx:
            get_arm("nope@1")
        self.assertIn("bge-m3@8192", str(ctx.exception))

    def test_the_legacy_arm_is_no_longer_a_valid_name(self):
        with self.assertRaises(KeyError):
            get_arm("legacy")

    def test_resolve_arm_defaults_to_bge_m3_at_its_native_window(self):
        # O braço padrão da interface desde o ticket 09, medido no notebook.
        self.assertEqual(resolve_arm(None, environ={}).name, "bge-m3@8192")

    def test_an_empty_configuration_falls_back_to_the_default(self):
        self.assertEqual(resolve_arm(None, environ={"EMBEDDING_ARM": ""}).name, "bge-m3@8192")

    def test_going_back_to_minilm_is_only_configuration(self):
        got = resolve_arm(None, environ={"EMBEDDING_ARM": "MiniLM@256"})
        self.assertEqual(got.name, "MiniLM@256")

    def test_resolve_arm_reads_the_configured_arm(self):
        self.assertEqual(
            resolve_arm(None, environ={"EMBEDDING_ARM": "bge-m3@8192"}).name, "bge-m3@8192"
        )

    def test_resolve_arm_prefers_the_explicit_name_over_the_configuration(self):
        got = resolve_arm("MiniLM@256", environ={"EMBEDDING_ARM": "bge-m3@8192"})
        self.assertEqual(got.name, "MiniLM@256")


class IndexDefinitionTest(unittest.TestCase):
    def test_an_arm_indexes_its_own_field_with_its_dimension(self):
        a = make_arm("bge-m3@8192", dim=1024)
        vector = next(f for f in vector_index_definition(a)["fields"] if f["type"] == "vector")
        self.assertEqual((vector["path"], vector["numDimensions"]), (a.field, 1024))

    def test_every_arm_filters_by_section_and_note_only(self):
        # Sem filtro por `embedding_model`: cada braço já mora no próprio campo.
        for a in ARMS:
            with self.subTest(arm=a.name):
                filters = {
                    f["path"] for f in vector_index_definition(a)["fields"] if f["type"] == "filter"
                }
                self.assertEqual(filters, {"section", "note_id"})


class PurityTest(unittest.TestCase):
    def test_importing_the_registry_loads_no_heavy_dependency(self):
        probe = (
            "import sys; import tcc_rag.arms; "
            "heavy = {'torch', 'pymongo', 'sentence_transformers'} & set(sys.modules); "
            "print(','.join(sorted(heavy)))"
        )
        # Processo novo: neste aqui, outro teste já pode ter carregado o pymongo.
        src = str(Path(__file__).resolve().parent.parent / "src")
        out = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONPATH": src},
        ).stdout.strip()
        self.assertEqual(out, "")


if __name__ == "__main__":
    unittest.main()
