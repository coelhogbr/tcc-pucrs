"""Testes da procedência e da reprodução na avaliação (`tcc_rag.evaluation`).

Nenhum número do volume pode perder a origem: todo arquivo de resultado diz o
braço, a revisão do modelo, o gold set, o recorte e os parâmetros da busca. E a
validação diz sem ambiguidade se o MRR publicado foi reproduzido.
"""

import unittest

from tcc_rag.arms import MINILM_256
from tcc_rag.cuts import FULL, Cut
from tcc_rag.evaluation import check_reproduction, result_config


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
            arm=MINILM_256, gold="g.json", cut=FULL, pool=50, num_candidates=200, k_values=[1], exact=True
        )

        self.assertIs(config["exact"], True)
        self.assertIsNone(config["num_candidates"])

    def test_full_corpus_is_recorded_as_a_cut_too(self):
        config = result_config(
            arm=MINILM_256, gold="g.json", cut=FULL, pool=50, num_candidates=200, k_values=[1]
        )

        self.assertEqual(config["cut"]["name"], FULL.name)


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


if __name__ == "__main__":
    unittest.main()
