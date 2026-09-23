"""Testes do estágio `$vectorSearch` montado pela recuperação.

O que o pesquisador perceberia se quebrasse: o recorte de notas aplicado depois
da busca (o pool ANN sorteado entre as 8k e não entre as 1k), um braço buscando
no campo de outro, ou um filtro de nota mandado a um índice que não o declara.
Confere-se o formato da consulta, não se ela acha as notas — isso é o teste de
aceitação contra o Mongo real.
"""

import unittest

from tcc_rag.arms import LEGACY, MINILM_256
from tcc_rag.retrieval import vector_search_stage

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

    def test_empty_note_list_is_refused(self):
        # Um recorte vazio devolveria zero vizinhos e MRR 0 sem erro nenhum.
        with self.assertRaises(ValueError):
            vector_search_stage(MINILM_256, _QVEC, k=5, num_candidates=100, note_ids=[])

    def test_note_list_on_an_index_without_the_note_filter_is_refused(self):
        # O índice legado não declara `note_id` como filtro.
        with self.assertRaises(ValueError):
            vector_search_stage(LEGACY, _QVEC, k=5, num_candidates=100, note_ids=["a"])


if __name__ == "__main__":
    unittest.main()
