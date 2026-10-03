"""Testes da procedência e da reprodução na avaliação (`tcc_rag.evaluation`).

Nenhum número do volume pode perder a origem: todo arquivo de resultado diz o
braço, a revisão do modelo, o gold set, o recorte e os parâmetros da busca. E a
validação diz sem ambiguidade se o MRR publicado foi reproduzido.
"""

import unittest

from tcc_rag.arms import MINILM_256
from tcc_rag.cuts import FULL, Cut
from tcc_rag.evaluation import check_reproduction, precision_at_k, result_config, section_fraction


SEARCHABLE = {"sections": 10, "notes": 2}


class ResultConfigTest(unittest.TestCase):
    def test_records_arm_revision_gold_cut_and_search_parameters(self):
        cut = Cut(name="first-2", note_ids=("a", "b"), source="discharge.csv.gz, 2 primeiras")

        config = result_config(
            arm=MINILM_256,
            gold="eval/gold_set.json",
            cut=cut,
            pool=50,
            num_candidates=200,
            k_values=[1, 3, 5, 10],
            query_rewrite="off",
            searchable=SEARCHABLE,
        )

        self.assertEqual(config["arm"], "MiniLM@256")
        self.assertEqual(config["embedding_model"], MINILM_256.model)
        self.assertEqual(config["model_revision"], MINILM_256.revision)
        self.assertEqual(config["window"], 256)
        self.assertEqual(config["field"], MINILM_256.field)
        self.assertEqual(config["index"], MINILM_256.index)
        self.assertEqual(config["gold"], "eval/gold_set.json")
        self.assertEqual(config["cut"], cut.describe())
        self.assertEqual(config["pool"], 50)
        self.assertEqual(config["num_candidates"], 200)
        self.assertEqual(config["k_values"], [1, 3, 5, 10])
        self.assertIs(config["exact"], False)

    def test_exact_search_is_recorded_without_a_candidate_pool(self):
        config = result_config(
            arm=MINILM_256, gold="g.json", cut=FULL, pool=50, num_candidates=200, k_values=[1], exact=True,
            query_rewrite="off", searchable=SEARCHABLE,
        )

        self.assertIs(config["exact"], True)
        self.assertIsNone(config["num_candidates"])

    def test_full_corpus_is_recorded_as_a_cut_too(self):
        config = result_config(
            arm=MINILM_256, gold="g.json", cut=FULL, pool=50, num_candidates=200, k_values=[1],
            query_rewrite="off", searchable=SEARCHABLE,
        )

        self.assertEqual(config["cut"]["name"], FULL.name)


    def test_records_the_query_rewrite_state_and_what_the_search_could_see(self):
        searchable = {"sections": 89426, "notes": 7989}

        config = result_config(
            arm=MINILM_256,
            gold="g.json",
            cut=FULL,
            pool=50,
            num_candidates=200,
            k_values=[1],
            query_rewrite="on",
            searchable=searchable,
        )

        self.assertEqual(config["query_rewrite"], "on")
        self.assertEqual(config["searchable"], {"sections": 89426, "notes": 7989})


class CheckReproductionTest(unittest.TestCase):
    def test_same_value_at_the_published_precision_is_reproduced(self):
        # 0,8125 foi publicado como 0,812: três casas.
        check = check_reproduction(obtained=0.8125, published=0.812)

        self.assertTrue(check["reproduced"])
        self.assertEqual(check["published"], 0.812)
        self.assertEqual(check["obtained"], 0.8125)

    def test_divergence_reports_by_how_much(self):
        check = check_reproduction(obtained=0.8403, published=0.882)

        self.assertFalse(check["reproduced"])
        self.assertAlmostEqual(check["difference"], -0.0417)

    def test_one_query_moving_one_rank_is_not_reproduced(self):
        # 12 consultas: uma consulta do rank 1 para o 2 tira 0,0417 do MRR.
        self.assertFalse(check_reproduction(obtained=0.882 - 0.5 / 12, published=0.882)["reproduced"])


class PrecisionAtKTest(unittest.TestCase):
    """Precisão@k sobre vizinhos julgados, em ordem de rank: para a consulta com
    185 notas certas, que o MRR não mede."""

    def test_fraction_of_the_top_k_judged_relevant(self):
        verdicts = [True, False, True, True, False, False, False, False, False, False]

        self.assertAlmostEqual(precision_at_k(verdicts, 10), 0.3)
        self.assertAlmostEqual(precision_at_k(verdicts, 4), 0.75)

    def test_neighbors_past_k_do_not_count(self):
        self.assertEqual(precision_at_k([False, False, True, True], 2), 0.0)

    def test_fewer_judged_neighbors_than_k_is_refused(self):
        # Um vizinho sem julgamento não pode virar erro em silêncio.
        with self.assertRaises(ValueError):
            precision_at_k([True, True], 10)

    def test_k_must_be_positive(self):
        with self.assertRaises(ValueError):
            precision_at_k([True], 0)


class SectionFractionTest(unittest.TestCase):
    """Fração do top-k que vem de uma seção: o número de partida da armadilha
    do Family History."""

    def test_fraction_of_the_top_k_from_the_section(self):
        sections = ["Family History"] * 8 + ["Social History", "Past Medical History"]

        self.assertAlmostEqual(section_fraction(sections, "Family History", 10), 0.8)
        self.assertAlmostEqual(section_fraction(sections, "Social History", 10), 0.1)

    def test_neighbors_past_k_do_not_count(self):
        sections = ["Discharge Diagnosis", "Family History", "Family History"]

        self.assertEqual(section_fraction(sections, "Family History", 1), 0.0)

    def test_section_name_must_match_exactly(self):
        self.assertEqual(section_fraction(["Family History"], "family history", 1), 0.0)

    def test_fewer_neighbors_than_k_is_refused(self):
        with self.assertRaises(ValueError):
            section_fraction(["Family History"], "Family History", 10)


if __name__ == "__main__":
    unittest.main()
