"""Testes da política de recuperação e do colapso por paciente (`tcc_rag.policy`).

O que o pesquisador perceberia se quebrasse: o mesmo histórico familiar,
copiado entre internações, ocupando várias posições do top-K; dois pacientes
com a mesma frase fundidos num só; o contexto encolhendo em silêncio depois do
colapso, ou sendo completado com as cópias que o colapso tirou.
"""

import unittest
from dataclasses import dataclass

from tcc_rag.policy import (
    BASELINE,
    COLLAPSE,
    DEFAULT_POLICY,
    POLICIES,
    collapse_repeats,
    get_policy,
    search_limit,
)


@dataclass
class Hit:
    """Vizinho mínimo: o colapso só lê paciente e texto."""

    name: str
    subject_id: int
    text: str
    score: float = 0.0


def hits(*specs):
    """Vizinhos em ordem de rank, com score decrescente: (nome, paciente, texto)."""
    return [Hit(name, subject, text, 1.0 - rank / 100) for rank, (name, subject, text) in enumerate(specs)]


def names(items):
    return [h.name for h in items]


class CollapseRepeatsTest(unittest.TestCase):
    def test_same_patient_and_same_text_collapse(self):
        neighbors = hits(("a", 1, "mother with breast cancer"), ("b", 1, "mother with breast cancer"))

        kept, collapsed = collapse_repeats(neighbors)

        self.assertEqual(names(kept), ["a"])
        self.assertEqual(names(collapsed), ["b"])

    def test_same_text_from_different_patients_does_not_collapse(self):
        neighbors = hits(("a", 1, "mother with breast cancer"), ("b", 2, "mother with breast cancer"))

        kept, collapsed = collapse_repeats(neighbors)

        self.assertEqual(names(kept), ["a", "b"])
        self.assertEqual(collapsed, [])

    def test_different_text_from_the_same_patient_does_not_collapse(self):
        neighbors = hits(("a", 1, "mother with breast cancer"), ("b", 1, "s/p mastectomy"))

        kept, _ = collapse_repeats(neighbors)

        self.assertEqual(names(kept), ["a", "b"])

    def test_the_highest_score_is_kept(self):
        neighbors = hits(("top", 1, "father with diabetes"), ("x", 2, "other"), ("copy", 1, "father with diabetes"))

        kept, collapsed = collapse_repeats(neighbors)

        self.assertEqual(names(kept), ["top", "x"])
        self.assertEqual(names(collapsed), ["copy"])
        self.assertGreater(kept[0].score, collapsed[0].score)

    def test_whitespace_and_case_do_not_separate_copies(self):
        neighbors = hits(
            ("a", 1, "Mother with  breast cancer\n"),
            ("b", 1, "  mother WITH breast\tcancer"),
        )

        kept, collapsed = collapse_repeats(neighbors)

        self.assertEqual(names(kept), ["a"])
        self.assertEqual(names(collapsed), ["b"])

    def test_k_distinct_neighbors_come_back_when_they_exist(self):
        # Três cópias do mesmo paciente no topo; os distintos vêm depois.
        neighbors = hits(
            ("fh1", 1, "fh"), ("fh2", 1, "fh"), ("fh3", 1, "fh"),
            ("d1", 2, "x"), ("d2", 3, "y"), ("d3", 4, "z"), ("d4", 5, "w"),
        )

        kept, collapsed = collapse_repeats(neighbors, k=3)

        self.assertEqual(names(kept), ["fh1", "d1", "d2"])
        self.assertEqual(names(collapsed), ["fh2", "fh3"])

    def test_copies_after_the_k_th_kept_neighbor_are_not_reported(self):
        # O que vem depois do K-ésimo mantido não foi olhado: não é descartado.
        neighbors = hits(("a", 1, "x"), ("b", 2, "y"), ("a2", 1, "x"))

        kept, collapsed = collapse_repeats(neighbors, k=2)

        self.assertEqual(names(kept), ["a", "b"])
        self.assertEqual(collapsed, [])

    def test_fewer_than_k_distinct_are_not_filled_with_copies(self):
        neighbors = hits(("a", 1, "fh"), ("a2", 1, "fh"), ("a3", 1, "fh"), ("b", 2, "x"))

        kept, collapsed = collapse_repeats(neighbors, k=3)

        self.assertEqual(names(kept), ["a", "b"])
        self.assertEqual(names(collapsed), ["a2", "a3"])

    def test_nothing_in_nothing_out(self):
        self.assertEqual(collapse_repeats([], k=10), ([], []))


class SearchLimitTest(unittest.TestCase):
    def test_without_collapse_the_search_asks_for_k(self):
        self.assertEqual(search_limit(10, BASELINE, num_candidates=200), 10)

    def test_with_collapse_the_search_asks_for_three_times_k(self):
        self.assertEqual(search_limit(10, COLLAPSE, num_candidates=200), 30)

    def test_the_ann_pool_caps_the_search(self):
        self.assertEqual(search_limit(10, COLLAPSE, num_candidates=20), 20)

    def test_the_cap_never_drops_below_k(self):
        # $vectorSearch recusa limit > numCandidates; a busca sem colapso já
        # vivia com isso, e o colapso não pode pedir menos do que ela.
        self.assertEqual(search_limit(10, COLLAPSE, num_candidates=5), 10)

    def test_exact_search_has_no_pool_to_cap(self):
        self.assertEqual(search_limit(10, COLLAPSE, num_candidates=None), 30)


class PolicyRegistryTest(unittest.TestCase):
    def test_today_s_behavior_is_the_default(self):
        self.assertIs(DEFAULT_POLICY, BASELINE)
        self.assertFalse(DEFAULT_POLICY.collapse)

    def test_policies_are_found_by_name(self):
        self.assertIs(get_policy("collapse"), COLLAPSE)
        self.assertEqual(list(POLICIES), ["baseline", "collapse"])

    def test_unknown_policy_is_refused_with_the_known_ones(self):
        with self.assertRaisesRegex(ValueError, "baseline, collapse"):
            get_policy("subject")


if __name__ == "__main__":
    unittest.main()
