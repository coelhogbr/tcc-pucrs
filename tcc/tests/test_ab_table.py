"""Testes da tabela do A/B (`tcc_rag.ab_table`).

A tabela é o número que o volume deve em §4.5.1 e §6. O que o pesquisador
perceberia se quebrasse: uma célula faltando ou repetida, células de parâmetros
de busca diferentes lado a lado, ou uma comparação subtraindo o braço errado.
"""

import unittest

from tcc_rag.ab_table import ARM_NAMES, CUT_NAMES, LANGUAGES, build_table, render_markdown

GOLDS = {lang.key: lang.gold for lang in LANGUAGES}


def result(arm, lang, cut, mrr, recalls=None, ranks=None, **search):
    """Um arquivo de resultado como o `evaluate_retrieval.py --out` grava."""
    recalls = recalls or {1: mrr, 3: mrr, 5: mrr, 10: mrr}
    ranks = ranks or {"q01": 1}
    config = {
        "arm": arm,
        "gold": GOLDS[lang],
        "cut": {"name": cut, "notes": None if cut == "full" else 1000},
        "pool": 50,
        "exact": True,
        "num_candidates": None,
        "k_values": [1, 3, 5, 10],
        "query_rewrite": "off",
        "searchable": {"sections": 89426 if cut == "full" else 11300, "notes": 7989 if cut == "full" else 999},
    }
    config.update(search)
    return {
        "config": config,
        "aggregate": {
            "n_queries": len(ranks),
            # O JSON grava as chaves de K como texto.
            "mean_recall_at_k": {str(k): v for k, v in recalls.items()},
            "mrr": mrr,
        },
        "per_query": [{"id": q, "first_relevant_rank": r} for q, r in ranks.items()],
    }


def cell_key(r):
    return (r["config"]["arm"], r["config"]["gold"], r["config"]["cut"]["name"])


def all_cells(mrr_of=lambda arm, lang, cut: 0.5):
    return [
        result(arm, lang.key, cut, mrr_of(arm, lang.key, cut))
        for arm in ARM_NAMES
        for lang in LANGUAGES
        for cut in CUT_NAMES
    ]


class BuildTableTest(unittest.TestCase):
    def test_the_design_has_eighteen_cells(self):
        self.assertEqual(len(ARM_NAMES) * len(LANGUAGES) * len(CUT_NAMES), 18)

    def test_each_cell_keeps_mrr_and_recall_of_its_own_file(self):
        results = all_cells()
        results[0] = result("MiniLM@256", "en", "full", 0.8125, recalls={1: 0.75, 3: 0.833, 5: 0.833, 10: 0.917})

        table = build_table(results)

        cell = table.cell("MiniLM@256", "en", "full")
        self.assertEqual(cell.mrr, 0.8125)
        self.assertEqual(cell.recall_at_k, {1: 0.75, 3: 0.833, 5: 0.833, 10: 0.917})

    def test_a_missing_cell_is_refused_by_name(self):
        missing = ("bge-m3@8192", GOLDS["pt_colloquial"], "first-1000")
        results = [r for r in all_cells() if cell_key(r) != missing]

        with self.assertRaisesRegex(ValueError, r"bge-m3@8192.*pt_colloquial.*first-1000"):
            build_table(results)

    def test_a_repeated_cell_is_refused(self):
        results = all_cells() + [result("MiniLM@256", "en", "full", 0.9)]

        with self.assertRaisesRegex(ValueError, "duas vezes"):
            build_table(results)

    def test_cells_with_different_search_parameters_are_refused(self):
        results = all_cells()
        results[5] = result("MiniLM@256", "pt_colloquial", "first-1000", 0.5, exact=False, num_candidates=200)

        with self.assertRaisesRegex(ValueError, "parâmetros de busca"):
            build_table(results)

    def test_cells_with_and_without_query_rewrite_are_refused(self):
        results = all_cells()
        results[7] = result("bge-m3@256", "en", "first-1000", 0.5, query_rewrite="on")

        with self.assertRaisesRegex(ValueError, "reescrita"):
            build_table(results)

    def test_an_arm_that_sees_other_sections_in_the_same_cut_is_refused(self):
        # Um braço sem o lote delta enxerga menos seções: a diferença mediria o acervo.
        results = all_cells()
        results[-1]["config"]["searchable"] = {"sections": 79178, "notes": 7989}

        with self.assertRaisesRegex(ValueError, "seções buscáveis"):
            build_table(results)

    def test_a_cut_with_a_different_note_list_is_refused(self):
        results = all_cells()
        for r in results:
            if r["config"]["cut"]["name"] == "first-1000":
                r["config"]["cut"]["note_ids_sha256"] = "sha256:aaa"
        results[1]["config"]["cut"]["note_ids_sha256"] = "sha256:bbb"

        with self.assertRaisesRegex(ValueError, "outra lista de notas"):
            build_table(results)

    def test_an_unknown_gold_set_is_refused(self):
        results = all_cells()
        results[0]["config"]["gold"] = "eval/outro.json"

        with self.assertRaisesRegex(ValueError, "eval/outro.json"):
            build_table(results)

    def test_records_the_shared_search_parameters(self):
        table = build_table(all_cells())

        self.assertEqual(table.search, {"pool": 50, "exact": True, "num_candidates": None, "k_values": [1, 3, 5, 10]})


class ComparisonsTest(unittest.TestCase):
    def setUp(self):
        mrrs = {"MiniLM@256": 0.25, "bge-m3@256": 0.5, "bge-m3@8192": 0.875}
        self.table = build_table(all_cells(lambda arm, lang, cut: mrrs[arm]))

    def test_model_effect_is_bge_m3_minus_minilm_in_the_same_window(self):
        effect = self.table.model_effect("pt_technical", "full")

        self.assertEqual(effect.mrr, 0.25)
        self.assertEqual(effect.recall_at_k[10], 0.25)

    def test_window_effect_is_bge_m3_8192_minus_bge_m3_256(self):
        effect = self.table.window_effect("en", "first-1000")

        self.assertEqual(effect.mrr, 0.375)
        self.assertEqual(effect.recall_at_k[1], 0.375)


class RenderMarkdownTest(unittest.TestCase):
    def test_shows_every_cell_and_both_comparisons(self):
        results = all_cells()
        results[0] = result("MiniLM@256", "en", "full", 0.8125, recalls={1: 0.75, 3: 0.8333, 5: 0.8333, 10: 0.9167})

        md = render_markdown(build_table(results))

        self.assertIn("| MiniLM@256 | 0,812 | 0,750 | 0,833 | 0,833 | 0,917 |", md)
        self.assertIn("Efeito do modelo", md)
        self.assertIn("Efeito da janela", md)
        for lang in LANGUAGES:
            self.assertIn(lang.label, md)

    def test_says_the_query_rewrite_state_and_the_searchable_sections_of_each_cut(self):
        on = render_markdown(build_table([dict(r, config={**r["config"], "query_rewrite": "on"}) for r in all_cells()]))
        off = render_markdown(build_table(all_cells()))

        self.assertIn("consulta de busca reescrita pelo LLM", on)
        self.assertIn("a própria consulta do gold set vai ao embedder", off)
        self.assertIn("acervo de 8k: 89 426 seções buscáveis de 7 989 notas", off)
        self.assertIn("recorte de 1k: 11 300 seções buscáveis de 999 notas", off)

    def test_deltas_carry_their_sign(self):
        mrrs = {"MiniLM@256": 0.5, "bge-m3@256": 0.25, "bge-m3@8192": 0.5}
        md = render_markdown(build_table(all_cells(lambda arm, lang, cut: mrrs[arm])))

        self.assertIn("−0,250", md)
        self.assertIn("+0,250", md)

    def test_shows_the_rank_of_the_target_note_per_query(self):
        results = all_cells()
        results[0] = result("MiniLM@256", "en", "full", 0.5, ranks={"q01": 2, "q02": None})

        md = render_markdown(build_table(results))

        self.assertRegex(md, r"\| q01 \| 2 \|")
        self.assertRegex(md, r"\| q02 \| — \|")


if __name__ == "__main__":
    unittest.main()
