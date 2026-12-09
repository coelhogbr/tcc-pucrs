"""Testes do estágio `$vectorSearch` montado pela recuperação.

O que o pesquisador perceberia se quebrasse: o recorte de notas aplicado depois
da busca (o pool ANN sorteado entre as 8k e não entre as 1k), um braço buscando
no campo de outro, Family History tirada depois da busca — as vagas dela ficariam
vazias em vez de irem aos próximos vizinhos.
Confere-se o formato da consulta, não se ela acha as notas — isso é o teste de
aceitação contra o Mongo real.

A busca com política (`search`) roda contra uma coleção falsa que devolve os
documentos na ordem do ranking: o que se confere é quantos vizinhos ela pede e
o que faz com as cópias.
"""

import unittest

import numpy as np

from tcc_rag.arms import ARMS, MINILM_256
from tcc_rag.policy import BASELINE, COLLAPSE, FAMILY_HISTORY, NEVER_FAMILY_HISTORY, SUBJECT
from tcc_rag.retrieval import search, vector_search_stage

_QVEC = [0.1, 0.2, 0.3]


class VectorSearchStageTest(unittest.TestCase):
    def test_searches_the_arm_field_and_index(self):
        stage = vector_search_stage(MINILM_256, _QVEC, k=50, num_candidates=200)["$vectorSearch"]

        self.assertEqual(stage["index"], MINILM_256.index)
        self.assertEqual(stage["path"], MINILM_256.field)
        self.assertEqual(stage["limit"], 50)
        self.assertEqual(stage["numCandidates"], 200)
        self.assertNotIn("filter", stage)

    def test_note_list_becomes_a_filter_inside_the_vector_search(self):
        stage = vector_search_stage(
            MINILM_256, _QVEC, k=50, num_candidates=200, note_ids=["a-DS-1", "b-DS-2"]
        )["$vectorSearch"]

        self.assertEqual(stage["filter"], {"note_id": {"$in": ["a-DS-1", "b-DS-2"]}})

    def test_section_and_note_list_are_combined(self):
        stage = vector_search_stage(
            MINILM_256, _QVEC, k=5, num_candidates=100, section="Discharge Diagnosis", note_ids=["a"]
        )["$vectorSearch"]

        self.assertEqual(
            stage["filter"],
            {"$and": [{"section": "Discharge Diagnosis"}, {"note_id": {"$in": ["a"]}}]},
        )

    def test_section_alone_keeps_the_plain_filter(self):
        stage = vector_search_stage(MINILM_256, _QVEC, k=5, num_candidates=100, section="HPI")

        self.assertEqual(stage["$vectorSearch"]["filter"], {"section": "HPI"})

    def test_exact_search_drops_the_candidate_pool(self):
        # ENN compara a consulta com todo vetor do recorte: sem pool ANN, o
        # resultado não depende do grafo HNSW com que o índice foi montado.
        stage = vector_search_stage(
            MINILM_256, _QVEC, k=50, num_candidates=200, note_ids=["a"], exact=True
        )["$vectorSearch"]

        self.assertIs(stage["exact"], True)
        self.assertNotIn("numCandidates", stage)
        self.assertEqual(stage["filter"], {"note_id": {"$in": ["a"]}})

    def test_excluded_sections_become_a_filter_inside_the_vector_search(self):
        stage = vector_search_stage(
            MINILM_256, _QVEC, k=10, num_candidates=200, exclude_sections=[FAMILY_HISTORY]
        )["$vectorSearch"]

        self.assertEqual(stage["filter"], {"section": {"$nin": [FAMILY_HISTORY]}})

    def test_excluded_sections_and_note_list_are_combined(self):
        stage = vector_search_stage(
            MINILM_256, _QVEC, k=10, num_candidates=200, note_ids=["a"], exclude_sections=[FAMILY_HISTORY]
        )["$vectorSearch"]

        self.assertEqual(
            stage["filter"],
            {"$and": [{"note_id": {"$in": ["a"]}}, {"section": {"$nin": [FAMILY_HISTORY]}}]},
        )

    def test_no_excluded_section_leaves_no_filter(self):
        stage = vector_search_stage(MINILM_256, _QVEC, k=10, num_candidates=200, exclude_sections=())

        self.assertNotIn("filter", stage["$vectorSearch"])

    def test_empty_note_list_is_refused(self):
        # Um recorte vazio devolveria zero vizinhos e MRR 0 sem erro nenhum.
        with self.assertRaises(ValueError):
            vector_search_stage(MINILM_256, _QVEC, k=5, num_candidates=100, note_ids=[])

    def test_every_arm_accepts_the_note_list(self):
        # Todo índice declara `note_id` como filtro: o recorte de 1k vale em qualquer braço.
        for arm in ARMS:
            with self.subTest(arm=arm.name):
                stage = vector_search_stage(arm, _QVEC, k=5, num_candidates=100, note_ids=["a"])
                self.assertEqual(stage["$vectorSearch"]["filter"], {"note_id": {"$in": ["a"]}})


class FakeEmbedder:
    name = "fake"
    dim = MINILM_256.dim

    def __init__(self):
        self.encoded: list[str] = []

    def encode(self, texts, batch_size=16):
        self.encoded.extend(texts)
        return np.zeros((len(texts), self.dim))


class FakeCollection:
    """Devolve até `limit` dos documentos, na ordem dada, e guarda o pipeline."""

    def __init__(self, docs):
        self.docs = docs
        self.pipeline = None

    def aggregate(self, pipeline):
        self.pipeline = pipeline
        return iter(self.docs[: pipeline[0]["$vectorSearch"]["limit"]])


def doc(note_id, subject_id, text, score):
    return {
        "note_id": note_id,
        "subject_id": subject_id,
        "section": "Family History",
        "section_order": 3,
        "text": text,
        "char_count": len(text),
        "score": score,
    }


def search_in(coll, policy, k=2, query="paciente com câncer de mama", **kwargs):
    return search(coll, query, FakeEmbedder(), MINILM_256, k=k, policy=policy, **kwargs)


def vector_filter(coll):
    return coll.pipeline[0]["$vectorSearch"].get("filter")


class FamilyHistoryRuleSearchTest(unittest.TestCase):
    """A regra de Family History chega ao filtro do estágio, e o resultado diz se ela entrou."""

    def setUp(self):
        self.docs = [doc("1-DS-1", 1, "Mother with breast cancer", 0.9)]

    def test_a_question_about_the_patient_searches_without_family_history(self):
        coll = FakeCollection(self.docs)

        result = search_in(coll, SUBJECT)

        self.assertEqual(vector_filter(coll), {"section": {"$nin": [FAMILY_HISTORY]}})
        self.assertFalse(result.family_history)

    def test_a_question_about_the_family_searches_as_today(self):
        coll = FakeCollection(self.docs)

        result = search_in(coll, SUBJECT, query="pacientes com história familiar de câncer de mama")

        self.assertIsNone(vector_filter(coll))
        self.assertTrue(result.family_history)

    def test_never_drops_family_history_from_a_question_about_the_family(self):
        coll = FakeCollection(self.docs)

        result = search_in(coll, NEVER_FAMILY_HISTORY, query="family history of breast cancer")

        self.assertEqual(vector_filter(coll), {"section": {"$nin": [FAMILY_HISTORY]}})
        self.assertFalse(result.family_history)

    def test_the_exclusion_is_combined_with_the_note_cut(self):
        coll = FakeCollection(self.docs)

        search_in(coll, SUBJECT, note_ids=["1-DS-1"])

        self.assertEqual(
            vector_filter(coll),
            {"$and": [{"note_id": {"$in": ["1-DS-1"]}}, {"section": {"$nin": [FAMILY_HISTORY]}}]},
        )

    def test_baseline_reports_family_history_in(self):
        result = search_in(FakeCollection(self.docs), BASELINE, num_candidates=100)

        self.assertTrue(result.family_history)


class SearchQueryTest(unittest.TestCase):
    """A consulta de busca vai ao embedder; a pergunta é o que a regra de Family History lê."""

    def setUp(self):
        self.coll = FakeCollection([doc("1-DS-1", 1, "Mother with breast cancer", 0.9)])
        self.embedder = FakeEmbedder()

    def test_the_embedder_gets_the_search_query(self):
        search(
            self.coll, "breast cancer", self.embedder, MINILM_256, k=2, policy=SUBJECT,
            question="Me fale sobre uma paciente com câncer de mama.",
        )

        self.assertEqual(self.embedder.encoded, ["breast cancer"])

    def test_the_family_rule_reads_the_question_not_the_search_query(self):
        # A reescrita pode perder o parentesco; a lista de termos é PT/EN e lê a pergunta.
        result = search(
            self.coll, "breast cancer", self.embedder, MINILM_256, k=2, policy=SUBJECT,
            question="A mãe da paciente teve câncer de mama?",
        )

        self.assertIsNone(vector_filter(self.coll))
        self.assertTrue(result.family_history)


class SearchTest(unittest.TestCase):
    def setUp(self):
        # O mesmo histórico familiar em três internações do paciente 1, no topo.
        self.docs = [
            doc("1-DS-1", 1, "Mother with breast cancer", 0.9),
            doc("1-DS-2", 1, "mother with  breast cancer", 0.9),
            doc("1-DS-3", 1, "Mother with breast cancer", 0.9),
            doc("2-DS-1", 2, "Mother with breast cancer", 0.8),
            doc("3-DS-1", 3, "Sister with ovarian cancer", 0.7),
        ]

    def test_baseline_asks_for_k_and_keeps_every_neighbor(self):
        coll = FakeCollection(self.docs)

        result = search_in(coll, BASELINE, num_candidates=100)

        self.assertEqual(coll.pipeline[0]["$vectorSearch"]["limit"], 2)
        self.assertEqual([c.note_id for c in result.kept], ["1-DS-1", "1-DS-2"])
        self.assertEqual(result.collapsed, [])

    def test_collapse_asks_for_three_times_k_and_returns_k_distinct(self):
        coll = FakeCollection(self.docs)

        result = search_in(coll, COLLAPSE, num_candidates=100)

        self.assertEqual(coll.pipeline[0]["$vectorSearch"]["limit"], 6)
        self.assertEqual([c.note_id for c in result.kept], ["1-DS-1", "2-DS-1"])
        self.assertEqual([c.note_id for c in result.collapsed], ["1-DS-2", "1-DS-3"])

    def test_neighbors_keep_the_rank_order_of_everything_looked_at(self):
        result = search_in(FakeCollection(self.docs), COLLAPSE, num_candidates=100)

        self.assertEqual([c.note_id for c in result.neighbors], ["1-DS-1", "1-DS-2", "1-DS-3", "2-DS-1"])

    def test_the_request_fits_the_ann_pool(self):
        coll = FakeCollection(self.docs)

        search_in(coll, COLLAPSE, num_candidates=4)

        stage = coll.pipeline[0]["$vectorSearch"]
        self.assertEqual((stage["limit"], stage["numCandidates"]), (4, 4))

    def test_exact_search_asks_for_three_times_k(self):
        coll = FakeCollection(self.docs)

        search_in(coll, COLLAPSE, num_candidates=4, exact=True)

        self.assertEqual(coll.pipeline[0]["$vectorSearch"]["limit"], 6)


if __name__ == "__main__":
    unittest.main()
