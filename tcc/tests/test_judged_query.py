"""Testes da consulta julgada (`tcc_rag.judged_query`).

O que o pesquisador perceberia se quebrasse: um vizinho sem veredito contado
como erro em silêncio, um pai com diabetes contado como acerto, um braço
faltando no relatório, ou um veredito velho preso a um vizinho que mudou.
"""

import unittest

from tcc_rag.judged_query import (
    ARM_NAMES,
    FAMILY_HISTORY,
    merge_neighbors,
    render_markdown,
    summarize,
)


def neighbor(rank, section="Discharge Diagnosis", verdict="relevant", note_id=None, reason="motivo"):
    return {
        "rank": rank,
        "note_id": note_id or f"n{rank}",
        "section": section,
        "score": 0.9 - rank / 100,
        "verdict": verdict,
        "reason": reason,
    }


def judged(**overrides):
    """Um arquivo de julgamentos com 10 vizinhos relevantes por braço, salvo `overrides[arm]`."""
    return {
        "query": "paciente diabético que sofreu amputação",
        "arms": [
            {"arm": arm, "neighbors": overrides.get(arm, [neighbor(r) for r in range(1, 11)])}
            for arm in ARM_NAMES
        ],
    }


class SummarizeTest(unittest.TestCase):
    def test_precision_and_family_history_fraction_per_arm(self):
        minilm = [neighbor(r, FAMILY_HISTORY, "not_relevant") for r in range(1, 9)]
        minilm += [neighbor(9), neighbor(10, "Social History", "not_relevant")]

        summaries = {s.arm: s for s in summarize(judged(**{"MiniLM@256": minilm}))}

        self.assertEqual(list(summaries), list(ARM_NAMES))
        self.assertAlmostEqual(summaries["MiniLM@256"].precision, 0.1)
        self.assertAlmostEqual(summaries["MiniLM@256"].section_fraction, 0.8)
        self.assertAlmostEqual(summaries["bge-m3@8192"].precision, 1.0)
        self.assertAlmostEqual(summaries["bge-m3@8192"].section_fraction, 0.0)

    def test_neighbor_without_verdict_is_refused(self):
        neighbors = [neighbor(r) for r in range(1, 11)]
        neighbors[4]["verdict"] = None

        with self.assertRaisesRegex(ValueError, "rank 5"):
            summarize(judged(**{"bge-m3@256": neighbors}))

    def test_neighbor_without_reason_is_refused(self):
        neighbors = [neighbor(r) for r in range(1, 11)]
        neighbors[0]["reason"] = "  "

        with self.assertRaisesRegex(ValueError, "motivo"):
            summarize(judged(**{"bge-m3@256": neighbors}))

    def test_family_history_judged_relevant_is_refused(self):
        # O familiar com diabetes nunca é o paciente, mesmo que a nota fale da
        # amputação do paciente em outra seção.
        neighbors = [neighbor(r) for r in range(1, 11)]
        neighbors[2] = neighbor(3, FAMILY_HISTORY, "relevant")

        with self.assertRaisesRegex(ValueError, FAMILY_HISTORY):
            summarize(judged(**{"MiniLM@256": neighbors}))

    def test_fewer_than_k_neighbors_is_refused(self):
        with self.assertRaises(ValueError):
            summarize(judged(**{"MiniLM@256": [neighbor(r) for r in range(1, 10)]}))

    def test_ranks_out_of_order_are_refused(self):
        neighbors = [neighbor(r) for r in range(1, 11)]
        neighbors[0], neighbors[1] = neighbors[1], neighbors[0]

        with self.assertRaisesRegex(ValueError, "rank"):
            summarize(judged(**{"MiniLM@256": neighbors}))

    def test_missing_arm_is_refused(self):
        data = judged()
        data["arms"] = data["arms"][:2]

        with self.assertRaisesRegex(ValueError, "bge-m3@8192"):
            summarize(data)

    def test_unknown_verdict_is_refused(self):
        neighbors = [neighbor(r) for r in range(1, 11)]
        neighbors[0]["verdict"] = "maybe"

        with self.assertRaises(ValueError):
            summarize(judged(**{"MiniLM@256": neighbors}))


class MergeNeighborsTest(unittest.TestCase):
    def test_verdict_is_kept_for_the_same_section_of_the_same_note(self):
        previous = [neighbor(1, verdict="relevant", note_id="a", reason="pé diabético amputado")]
        found = [
            {"rank": 1, "note_id": "b", "section": "Discharge Diagnosis", "score": 0.95},
            {"rank": 2, "note_id": "a", "section": "Discharge Diagnosis", "score": 0.9},
        ]

        merged = merge_neighbors(found, previous)

        self.assertIsNone(merged[0]["verdict"])
        self.assertEqual(merged[0]["reason"], "")
        self.assertEqual(merged[1]["verdict"], "relevant")
        self.assertEqual(merged[1]["reason"], "pé diabético amputado")
        self.assertEqual(merged[1]["rank"], 2)

    def test_same_note_in_another_section_is_a_new_neighbor(self):
        previous = [neighbor(1, section="Discharge Diagnosis", note_id="a")]
        found = [{"rank": 1, "note_id": "a", "section": FAMILY_HISTORY, "score": 0.9}]

        self.assertIsNone(merge_neighbors(found, previous)[0]["verdict"])


class RenderMarkdownTest(unittest.TestCase):
    def test_report_has_precision_and_family_history_fraction_for_every_arm(self):
        minilm = [neighbor(r, FAMILY_HISTORY, "not_relevant") for r in range(1, 9)]
        minilm += [neighbor(9), neighbor(10)]
        data = judged(**{"MiniLM@256": minilm})

        text = render_markdown(data, summarize(data))

        self.assertIn("paciente diabético que sofreu amputação", text)
        self.assertIn("| MiniLM@256 | 0,20 | 2/10 | 0,80 | 8/10 |", text)
        self.assertIn("| bge-m3@8192 | 1,00 | 10/10 | 0,00 | 0/10 |", text)


if __name__ == "__main__":
    unittest.main()
