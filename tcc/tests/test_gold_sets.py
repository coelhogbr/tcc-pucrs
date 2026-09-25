"""Testes da paridade entre o gold set em inglês e as versões em português.

As três versões de cada consulta só são comparáveis se apontarem para as mesmas
notas: mesmo id, mesmo gabarito, mesmo formato. Uma consulta em português que
mudasse de nota-alvo mediria outra coisa, e a célula da tabela do A/B mentiria.
"""

import json
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
ENGLISH = EVAL_DIR / "gold_set.json"
PORTUGUESE = {
    "technical": EVAL_DIR / "gold_set_pt_technical.json",
    "colloquial": EVAL_DIR / "gold_set_pt_colloquial.json",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class PortugueseGoldSetTest(unittest.TestCase):
    def setUp(self):
        self.english = load(ENGLISH)

    def test_same_ids_and_relevant_notes_as_english(self):
        expected = {q["id"]: q["relevant_note_ids"] for q in self.english["queries"]}
        for version, path in PORTUGUESE.items():
            with self.subTest(version=version):
                queries = load(path)["queries"]
                self.assertEqual([q["id"] for q in queries], list(expected))
                self.assertEqual(
                    {q["id"]: q["relevant_note_ids"] for q in queries}, expected
                )

    def test_same_format_as_english(self):
        top_keys = set(self.english)
        query_keys = set(self.english["queries"][0])
        for version, path in PORTUGUESE.items():
            with self.subTest(version=version):
                gold = load(path)
                self.assertEqual(set(gold), top_keys)
                for q in gold["queries"]:
                    self.assertEqual(set(q), query_keys)
                    self.assertTrue(q["query"].strip())

    def test_methodology_describes_how_the_version_was_produced(self):
        for version, path in PORTUGUESE.items():
            with self.subTest(version=version):
                methodology = load(path)["methodology"]
                self.assertIn("language", methodology)
                self.assertIn("register", methodology)
                self.assertIn("produced_by", methodology)
                self.assertIn("reviewed_by", methodology)

    def test_versions_differ_from_each_other_and_from_english(self):
        english = [q["query"] for q in self.english["queries"]]
        technical = [q["query"] for q in load(PORTUGUESE["technical"])["queries"]]
        colloquial = [q["query"] for q in load(PORTUGUESE["colloquial"])["queries"]]
        for en, tec, col in zip(english, technical, colloquial):
            self.assertEqual(len({en, tec, col}), 3)


if __name__ == "__main__":
    unittest.main()
