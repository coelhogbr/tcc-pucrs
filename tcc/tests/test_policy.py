"""Testes da política de recuperação e do colapso por paciente (`tcc_rag.policy`).

O que o pesquisador perceberia se quebrasse: o mesmo histórico familiar,
copiado entre internações, ocupando várias posições do top-K; dois pacientes
com a mesma frase fundidos num só; o contexto encolhendo em silêncio depois do
colapso, ou sendo completado com as cópias que o colapso tirou; "paciente com
câncer de mama" buscando com Family History, ou "história familiar de câncer de
mama" buscando sem ela.
"""

import argparse
import unittest
from dataclasses import dataclass

from tcc_rag.policy import (
    ALWAYS,
    AUTO,
    BASELINE,
    COLLAPSE,
    DEFAULT_POLICY,
    FAMILY_HISTORY,
    FAMILY_HISTORY_RULES,
    FAMILY_TERMS,
    NEVER,
    NEVER_FAMILY_HISTORY,
    POLICIES,
    SUBJECT,
    RetrievalPolicy,
    add_policy_arguments,
    asks_about_family,
    collapse_repeats,
    excluded_sections,
    get_policy,
    policy_for,
    policy_from_args,
    search_limit,
    searches_family_history,
)

# As oito consultas sobre o paciente do conjunto julgado (`eval/judged/queries.json`).
PATIENT_QUERIES = (
    "paciente diabético que sofreu amputação",
    "diabetic patient who underwent an amputation",
    "paciente com câncer de mama",
    "patient with breast cancer",
    "paciente que teve infarto do miocárdio",
    "patient who had a myocardial infarction",
    "paciente que teve AVC",
    "patient who had a stroke",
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


class AsksAboutFamilyTest(unittest.TestCase):
    def test_every_term_triggers_in_a_sentence_of_its_language(self):
        sentences = {"pt": "paciente cuja {} teve câncer de mama", "en": "patient whose {} had breast cancer"}
        for language, terms in FAMILY_TERMS.items():
            for term in terms:
                with self.subTest(language=language, term=term):
                    self.assertTrue(asks_about_family(sentences[language].format(term)))

    def test_every_term_triggers_in_upper_case(self):
        for terms in FAMILY_TERMS.values():
            for term in terms:
                with self.subTest(term=term):
                    self.assertTrue(asks_about_family(f"{term.upper()} WITH BREAST CANCER"))

    def test_both_languages_have_terms(self):
        self.assertEqual(set(FAMILY_TERMS), {"pt", "en"})
        self.assertIn("história familiar", FAMILY_TERMS["pt"])
        self.assertIn("family", FAMILY_TERMS["en"])

    def test_the_family_queries_of_the_judged_set_trigger(self):
        for question in (
            "pacientes com história familiar de câncer de mama",
            "patients with a family history of breast cancer",
            "pacientes com história familiar de infarto do miocárdio",
            "family history of myocardial infarction",
        ):
            with self.subTest(question=question):
                self.assertTrue(asks_about_family(question))

    def test_the_patient_queries_of_the_judged_set_do_not_trigger(self):
        for question in PATIENT_QUERIES:
            with self.subTest(question=question):
                self.assertFalse(asks_about_family(question))

    def test_a_term_inside_another_word_does_not_trigger(self):
        for question in (
            "paciente com deficiência de tiamina",  # tia
            "paciente com painel viral positivo",  # pai
            "patient with parkinsonism",  # son
            "gaunt patient with weight loss",  # aunt
            "patient on a ventilator with high pressure ratio",  # tio
            "paciente com familiaridade com insulina",  # familia
            "paciente com matéria-prima de prótese",  # prima
        ):
            with self.subTest(question=question):
                self.assertFalse(asks_about_family(question))

    def test_a_hereditary_disease_of_the_patient_does_not_trigger(self):
        # "familiar" e "familial" soltos qualificam a doença do próprio
        # paciente: tratá-los como pergunta sobre a família traria a armadilha de volta.
        for question in (
            "paciente com hipercolesterolemia familiar",
            "paciente com polipose adenomatosa familiar",
            "patient with familial hypercholesterolemia",
        ):
            with self.subTest(question=question):
                self.assertFalse(asks_about_family(question))

    def test_family_history_phrases_trigger(self):
        for question in (
            "histórico familiar de infarto",
            "antecedentes familiares de câncer",
            "familial history of breast cancer",
        ):
            with self.subTest(question=question):
                self.assertTrue(asks_about_family(question))

    def test_missing_accents_still_trigger(self):
        # Quem digita sem acento pergunta a mesma coisa.
        self.assertTrue(asks_about_family("mae com cancer de mama"))
        self.assertTrue(asks_about_family("historia familiar de infarto"))

    def test_punctuation_does_not_hide_a_term(self):
        self.assertTrue(asks_about_family("breast cancer (mother)?"))


class SearchesFamilyHistoryTest(unittest.TestCase):
    def test_follows_the_rule(self):
        self.assertTrue(searches_family_history(BASELINE, "paciente com câncer de mama"))
        self.assertFalse(searches_family_history(SUBJECT, "paciente com câncer de mama"))
        self.assertTrue(searches_family_history(SUBJECT, "family history of breast cancer"))
        self.assertFalse(searches_family_history(NEVER_FAMILY_HISTORY, "family history of breast cancer"))


class ExcludedSectionsTest(unittest.TestCase):
    def test_auto_drops_family_history_when_the_question_is_about_the_patient(self):
        self.assertEqual(excluded_sections(SUBJECT, "paciente com câncer de mama"), (FAMILY_HISTORY,))

    def test_auto_keeps_family_history_when_the_question_is_about_the_family(self):
        self.assertEqual(excluded_sections(SUBJECT, "pacientes com história familiar de câncer de mama"), ())

    def test_always_ignores_the_question(self):
        self.assertEqual(excluded_sections(BASELINE, "paciente com câncer de mama"), ())
        self.assertEqual(excluded_sections(COLLAPSE, "paciente com câncer de mama"), ())

    def test_never_ignores_the_question(self):
        self.assertEqual(
            excluded_sections(NEVER_FAMILY_HISTORY, "pacientes com história familiar de câncer de mama"),
            (FAMILY_HISTORY,),
        )


class PolicyRegistryTest(unittest.TestCase):
    def test_subject_is_the_default(self):
        # Escolhida com as quatro políticas julgadas (docs/adr/0004).
        self.assertIs(DEFAULT_POLICY, SUBJECT)
        self.assertTrue(DEFAULT_POLICY.collapse)
        self.assertEqual(DEFAULT_POLICY.family_history, AUTO)

    def test_baseline_keeps_the_behavior_before_the_rules(self):
        self.assertEqual((BASELINE.collapse, BASELINE.family_history), (False, ALWAYS))

    def test_policies_are_found_by_name(self):
        self.assertIs(get_policy("collapse"), COLLAPSE)
        self.assertIs(get_policy("subject"), SUBJECT)
        self.assertEqual(list(POLICIES), ["baseline", "collapse", "never", "subject"])

    def test_never_and_subject_differ_from_collapse_only_in_the_family_history_rule(self):
        # É o que deixa a comparação com `collapse` medir só a regra.
        for policy in (NEVER_FAMILY_HISTORY, SUBJECT):
            with self.subTest(policy=policy.name):
                self.assertEqual(policy.collapse, COLLAPSE.collapse)
                self.assertNotEqual(policy.family_history, COLLAPSE.family_history)

    def test_unknown_policy_is_refused_with_the_known_ones(self):
        with self.assertRaisesRegex(ValueError, "baseline, collapse, never, subject"):
            get_policy("nothing")

    def test_unknown_family_history_rule_is_refused(self):
        with self.assertRaisesRegex(ValueError, "auto, always, never"):
            RetrievalPolicy("x", collapse=False, family_history="sometimes")


class PolicyArgumentsTest(unittest.TestCase):
    def parse(self, *argv):
        parser = argparse.ArgumentParser()
        add_policy_arguments(parser)
        return policy_from_args(parser.parse_args(argv))

    def test_no_option_gives_the_default_policy(self):
        self.assertIs(self.parse(), DEFAULT_POLICY)

    def test_options_pick_the_named_policy(self):
        self.assertIs(self.parse("--collapse", "off", "--family-history", "always"), BASELINE)
        self.assertIs(self.parse("--family-history", "never"), NEVER_FAMILY_HISTORY)

    def test_an_unnamed_combination_gets_a_composed_name(self):
        self.assertEqual(self.parse("--collapse", "off").name, "collapse-off+family-history-auto")

    def test_an_unknown_rule_is_refused_by_the_parser(self):
        with self.assertRaises(SystemExit):
            self.parse("--family-history", "sometimes")


class PolicyForTest(unittest.TestCase):
    def test_options_of_a_named_policy_give_that_policy(self):
        self.assertIs(policy_for(collapse=False, family_history=ALWAYS), BASELINE)
        self.assertIs(policy_for(collapse=True, family_history=AUTO), SUBJECT)
        self.assertIs(policy_for(collapse=True, family_history=NEVER), NEVER_FAMILY_HISTORY)

    def test_other_options_get_a_name_that_says_both(self):
        policy = policy_for(collapse=False, family_history=AUTO)

        self.assertEqual((policy.collapse, policy.family_history), (False, AUTO))
        self.assertEqual(policy.name, "collapse-off+family-history-auto")

    def test_every_combination_is_accepted(self):
        for collapse in (False, True):
            for rule in FAMILY_HISTORY_RULES:
                with self.subTest(collapse=collapse, rule=rule):
                    policy = policy_for(collapse=collapse, family_history=rule)
                    self.assertEqual((policy.collapse, policy.family_history), (collapse, rule))


if __name__ == "__main__":
    unittest.main()
