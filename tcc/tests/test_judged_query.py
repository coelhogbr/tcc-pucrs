"""Testes da consulta julgada (`tcc_rag.judged_query`).

O que o pesquisador perceberia se quebrasse: um vizinho sem veredito contado
como erro em silêncio, um pai com diabetes contado como acerto, um braço
faltando no relatório, ou um veredito velho preso a um vizinho que mudou; e,
com as políticas de recuperação, um veredito perdido entre políticas ou uma
política sumindo do relatório da armadilha; e, com as consultas sobre a
família, a mãe com câncer de mama recusada como acerto justamente onde ela é a
resposta, ou os dois tipos de consulta misturados numa média só; e, com a regra
de Family History, o custo de tirá-la de quem pergunta pela família sumindo do
relatório.
"""

import unittest

from tcc_rag.judged_query import (
    ARM_NAMES,
    FAMILY_HISTORY,
    aggregate,
    load_query_set,
    merge_neighbors,
    patient_of,
    render_markdown,
    render_trap_report,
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


def judged(about="patient", **overrides):
    """Um arquivo de julgamentos com 10 vizinhos relevantes por braço, salvo `overrides[arm]`."""
    return {
        "query": "paciente diabético que sofreu amputação",
        "about": about,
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

    def test_distinct_patients_in_the_top_k(self):
        # Três internações do paciente 10207476 e sete pacientes diferentes.
        neighbors = [neighbor(r, note_id=f"10207476-DS-{r}") for r in range(1, 4)]
        neighbors += [neighbor(r, note_id=f"{10000000 + r}-DS-1") for r in range(4, 11)]

        s = {s.arm: s for s in summarize(judged(**{"bge-m3@256": neighbors}))}["bge-m3@256"]

        self.assertEqual(s.patients, 8)
        self.assertAlmostEqual(s.patient_fraction, 0.8)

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

    def test_family_history_judged_relevant_is_accepted_in_a_family_query(self):
        # Na pergunta sobre a família, a mãe com câncer de mama é a resposta.
        neighbors = [neighbor(r, FAMILY_HISTORY, "relevant") for r in range(1, 11)]

        s = {s.arm: s for s in summarize(judged("family", **{"MiniLM@256": neighbors}))}["MiniLM@256"]

        self.assertAlmostEqual(s.precision, 1.0)
        self.assertAlmostEqual(s.section_fraction, 1.0)

    def test_judged_file_without_a_valid_about_is_refused(self):
        # Sem `about`, não há como saber se Family History pode ser acerto.
        data = judged()
        del data["about"]

        with self.assertRaisesRegex(ValueError, "about"):
            summarize(data)
        with self.assertRaisesRegex(ValueError, "relative"):
            summarize(judged("relative"))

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


def query_entry(query_id="diabetic_amputation", language="pt", about="patient", **overrides):
    return {
        "id": query_id,
        "title": "paciente diabético com amputação",
        "query": "paciente diabético que sofreu amputação",
        "language": language,
        "about": about,
        "condition": "diabetes com amputação",
        "criterion": "acerto quando o próprio paciente é diabético e sofreu amputação",
        **overrides,
    }


class LoadQuerySetTest(unittest.TestCase):
    def test_queries_come_back_in_file_order(self):
        data = {"queries": [query_entry("a", "pt"), query_entry("b", "en")]}

        queries = load_query_set(data)

        self.assertEqual([q.id for q in queries], ["a", "b"])
        self.assertEqual(queries[1].language, "en")
        self.assertEqual(queries[0].query, "paciente diabético que sofreu amputação")

    def test_every_query_says_whether_it_is_about_the_patient_or_the_family(self):
        data = {"queries": [query_entry("a"), query_entry("b", "en", "family")]}

        self.assertEqual([q.about for q in load_query_set(data)], ["patient", "family"])

    def test_about_outside_patient_and_family_is_refused(self):
        with self.assertRaisesRegex(ValueError, "relative"):
            load_query_set({"queries": [query_entry(about="relative")]})

    def test_query_without_about_is_refused(self):
        entry = query_entry()
        del entry["about"]

        with self.assertRaisesRegex(ValueError, "about"):
            load_query_set({"queries": [entry]})

    def test_repeated_id_is_refused(self):
        with self.assertRaisesRegex(ValueError, "a"):
            load_query_set({"queries": [query_entry("a"), query_entry("a", "en")]})

    def test_unknown_language_is_refused(self):
        with self.assertRaisesRegex(ValueError, "es"):
            load_query_set({"queries": [query_entry(language="es")]})

    def test_query_without_criterion_is_refused(self):
        # Sem critério escrito antes, o julgamento vira gosto de quem julga.
        with self.assertRaisesRegex(ValueError, "critério"):
            load_query_set({"queries": [query_entry(criterion=" ")]})

    def test_empty_set_is_refused(self):
        with self.assertRaises(ValueError):
            load_query_set({"queries": []})


class PatientOfTest(unittest.TestCase):
    def test_the_patient_is_the_prefix_of_the_mimic_note_id(self):
        self.assertEqual(patient_of("10207476-DS-12"), "10207476")


class AggregateTest(unittest.TestCase):
    def test_mean_precision_and_family_history_fraction_over_queries(self):
        # Consulta 1: MiniLM com 10 Family History e nenhum acerto.
        # Consulta 2: MiniLM com 4 acertos e 2 Family History.
        first = judged(**{"MiniLM@256": [neighbor(r, FAMILY_HISTORY, "not_relevant") for r in range(1, 11)]})
        second_minilm = [neighbor(r) for r in range(1, 5)]
        second_minilm += [neighbor(r, FAMILY_HISTORY, "not_relevant") for r in range(5, 7)]
        second_minilm += [neighbor(r, verdict="not_relevant") for r in range(7, 11)]
        second = judged(**{"MiniLM@256": second_minilm})

        totals = {a.arm: a for a in aggregate([summarize(first), summarize(second)])}

        self.assertEqual(list(totals), list(ARM_NAMES))
        minilm = totals["MiniLM@256"]
        self.assertEqual(minilm.queries, 2)
        self.assertAlmostEqual(minilm.mean_precision, 0.2)
        self.assertAlmostEqual(minilm.mean_section_fraction, 0.6)
        self.assertEqual((minilm.relevant, minilm.from_section, minilm.neighbors), (4, 12, 20))
        self.assertAlmostEqual(totals["bge-m3@256"].mean_precision, 1.0)
        self.assertAlmostEqual(minilm.mean_patient_fraction, 1.0)
        self.assertEqual(minilm.patients, 20)

    def test_no_queries_is_refused(self):
        with self.assertRaises(ValueError):
            aggregate([])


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

    def test_a_neighbor_still_unjudged_elsewhere_does_not_erase_a_verdict(self):
        # Os vereditos vêm de todas as políticas da consulta: o vizinho ainda sem
        # veredito numa delas não apaga o que foi julgado na outra.
        judged_before = neighbor(1, verdict="not_relevant", note_id="a", reason="mãe, não a paciente")
        pending = {**neighbor(4, note_id="a"), "verdict": None, "reason": ""}
        found = [{"rank": 1, "note_id": "a", "section": "Discharge Diagnosis", "score": 0.9}]

        merged = merge_neighbors(found, [judged_before, pending])

        self.assertEqual(merged[0]["verdict"], "not_relevant")
        self.assertEqual(merged[0]["reason"], "mãe, não a paciente")


class RenderMarkdownTest(unittest.TestCase):
    def test_report_says_whether_the_query_is_about_the_patient_or_the_family(self):
        data = judged("family")

        self.assertIn("**Sobre:** a família", render_markdown(data, summarize(data)))

    def test_report_has_precision_and_family_history_fraction_for_every_arm(self):
        minilm = [neighbor(r, FAMILY_HISTORY, "not_relevant") for r in range(1, 9)]
        minilm += [neighbor(9), neighbor(10)]
        data = judged(**{"MiniLM@256": minilm})

        text = render_markdown(data, summarize(data))

        self.assertIn("paciente diabético que sofreu amputação", text)
        self.assertIn("| MiniLM@256 | 0,20 | 2/10 | 0,80 | 8/10 | 10/10 |", text)
        self.assertIn("| bge-m3@8192 | 1,00 | 10/10 | 0,00 | 0/10 | 10/10 |", text)

    def test_report_names_the_policy_that_produced_the_neighbors(self):
        data = {**judged(), "policy": "collapse"}

        self.assertIn("**Política:** collapse", render_markdown(data, summarize(data)))

    def test_report_title_comes_from_the_judged_file(self):
        data = {**judged(), "title": "paciente com AVC", "query": "patient who had a stroke"}

        text = render_markdown(data, summarize(data))

        self.assertTrue(text.startswith("# Consulta julgada: paciente com AVC\n"))
        self.assertIn('"patient who had a stroke"', text)


class RenderTrapReportTest(unittest.TestCase):
    def setUp(self):
        self.queries = load_query_set(
            {"queries": [query_entry("dm_pt", "pt"), query_entry("dm_en", "en", query="diabetic amputee")]}
        )
        # MiniLM: 10 Family History em PT; 4 acertos e 2 Family History em EN.
        en_minilm = [neighbor(r) for r in range(1, 5)]
        en_minilm += [neighbor(r, FAMILY_HISTORY, "not_relevant") for r in range(5, 7)]
        en_minilm += [neighbor(r, verdict="not_relevant") for r in range(7, 11)]
        self.per_query = {
            "dm_pt": summarize(
                judged(**{"MiniLM@256": [neighbor(r, FAMILY_HISTORY, "not_relevant") for r in range(1, 11)]})
            ),
            "dm_en": summarize(judged(**{"MiniLM@256": en_minilm})),
        }
        # Com colapso, o PT do MiniLM tem 3 cópias de um paciente a menos: 3
        # acertos entram no lugar, e os 10 vizinhos são de 10 pacientes.
        collapsed_pt = [neighbor(r, FAMILY_HISTORY, "not_relevant") for r in range(1, 8)]
        collapsed_pt += [neighbor(r) for r in range(8, 11)]
        repeated_pt = [
            neighbor(r, FAMILY_HISTORY, "not_relevant", note_id=f"10207476-DS-{r}") for r in range(1, 4)
        ]
        repeated_pt += [neighbor(r, FAMILY_HISTORY, "not_relevant") for r in range(4, 11)]
        self.per_query["dm_pt"] = summarize(judged(**{"MiniLM@256": repeated_pt}))
        self.per_policy = {
            "baseline": self.per_query,
            "collapse": {
                "dm_pt": summarize(judged(**{"MiniLM@256": collapsed_pt})),
                "dm_en": self.per_query["dm_en"],
            },
        }

    def test_arm_rows_for_all_queries_and_for_each_language(self):
        text = render_trap_report(self.queries, {"baseline": self.per_query})

        self.assertIn("| MiniLM@256 | todas | baseline | 2 | 0,20 | 4/20 | 0,60 | 12/20 | 0,90 |", text)
        self.assertIn("| MiniLM@256 | pt | baseline | 1 | 0,00 | 0/10 | 1,00 | 10/10 | 0,80 |", text)
        self.assertIn("| MiniLM@256 | en | baseline | 1 | 0,40 | 4/10 | 0,20 | 2/10 | 1,00 |", text)
        self.assertIn("| bge-m3@8192 | todas | baseline | 2 | 1,00 | 20/20 | 0,00 | 0/20 | 1,00 |", text)

    def test_policies_side_by_side_under_each_arm_and_cut(self):
        text = render_trap_report(self.queries, self.per_policy)

        baseline = "| MiniLM@256 | pt | baseline | 1 | 0,00 | 0/10 | 1,00 | 10/10 | 0,80 |"
        collapse = "| MiniLM@256 | pt | collapse | 1 | 0,30 | 3/10 | 0,70 | 7/10 | 1,00 |"
        self.assertIn(baseline + "\n" + collapse + "\n", text)

    def test_one_row_per_query_and_policy_with_every_arm(self):
        text = render_trap_report(self.queries, self.per_policy)

        self.assertIn("| diabetic amputee | paciente | en | baseline | 0,40 · 0,20 · 1,00 | 1,00 · 0,00 · 1,00 | 1,00 · 0,00 · 1,00 |", text)
        self.assertIn("| paciente diabético que sofreu amputação | paciente | pt | collapse | 0,30 · 0,70 · 1,00 |", text)

    def test_family_queries_are_reported_apart_from_patient_queries(self):
        # Na consulta sobre a família, Family History é acerto: a média com as
        # consultas sobre o paciente não quer dizer nada.
        queries = self.queries + load_query_set(
            {"queries": [query_entry("fam_bc", "pt", "family", query="história familiar de câncer de mama")]}
        )
        family = [neighbor(r, FAMILY_HISTORY, "relevant") for r in range(1, 7)]
        family += [neighbor(r, verdict="not_relevant") for r in range(7, 11)]
        per_query = {**self.per_query, "fam_bc": summarize(judged("family", **{"MiniLM@256": family}))}

        text = render_trap_report(queries, {"baseline": per_query})

        patient = text.index("## Consultas sobre o paciente")
        family_at = text.index("## Consultas sobre a família")
        family_row = "| MiniLM@256 | todas | baseline | 1 | 0,60 | 6/10 | 0,60 | 6/10 | 1,00 |"
        patient_row = "| MiniLM@256 | todas | baseline | 2 | 0,20 | 4/20 | 0,60 | 12/20 | 0,90 |"
        self.assertTrue(patient < text.index(patient_row) < family_at)
        self.assertGreater(text.index(family_row), family_at)
        self.assertIn("| história familiar de câncer de mama | família | pt | baseline | 0,60 · 0,60 · 1,00 |", text)

    def test_without_family_queries_there_is_no_family_section(self):
        text = render_trap_report(self.queries, {"baseline": self.per_query})

        self.assertNotIn("sobre a família", text)

    def test_query_without_judgments_is_refused(self):
        with self.assertRaisesRegex(ValueError, "dm_en"):
            render_trap_report(self.queries, {"baseline": {"dm_pt": self.per_query["dm_pt"]}})

    def family_rule_report(self, policies=("baseline", "collapse", "never", "subject")):
        """Relatório com uma consulta sobre a família em que o MiniLM acerta 6 com
        Family History, 1 sem ela (`never`) e 5 com a regra `auto` (`subject`)."""
        queries = self.queries + load_query_set(
            {"queries": [query_entry("fam_bc", "pt", "family", query="história familiar de câncer de mama")]}
        )

        def family(hits, section=FAMILY_HISTORY):
            rows = [neighbor(r, section, "relevant") for r in range(1, hits + 1)]
            return rows + [neighbor(r, verdict="not_relevant") for r in range(hits + 1, 11)]

        by_policy = {
            "baseline": family(6),
            "collapse": family(6),
            "never": family(1, section="Social History"),
            "subject": family(5),
        }
        per_policy = {
            name: {
                "dm_pt": self.per_query["dm_pt"],
                "dm_en": self.per_query["dm_en"],
                "fam_bc": summarize(judged("family", **{"MiniLM@256": by_policy[name]})),
            }
            for name in policies
        }
        return render_trap_report(queries, per_policy)

    def test_family_queries_show_what_never_costs_and_auto_recovers(self):
        text = self.family_rule_report()

        section = text.index(f"## Consultas sobre a família: custo de tirar {FAMILY_HISTORY}")
        # precisão@10 com Family History (collapse), sem ela (never), com a
        # regra auto (subject); custo = never − collapse; recuperado = subject − never.
        row = "| MiniLM@256 | 0,60 | 0,10 | 0,50 | −0,50 | +0,40 |"
        self.assertGreater(text.index(row), section)
        self.assertIn("| bge-m3@8192 | 1,00 | 1,00 | 1,00 | +0,00 | +0,00 |", text)

    def test_without_the_three_policies_there_is_no_cost_section(self):
        text = self.family_rule_report(policies=("baseline", "collapse"))

        self.assertNotIn("custo de tirar", text)

    def test_query_missing_in_one_policy_names_the_policy(self):
        per_policy = {**self.per_policy, "collapse": {"dm_pt": self.per_policy["collapse"]["dm_pt"]}}

        with self.assertRaisesRegex(ValueError, "collapse.*dm_en"):
            render_trap_report(self.queries, per_policy)


if __name__ == "__main__":
    unittest.main()
