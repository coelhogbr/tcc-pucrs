"""Testes da consulta de busca (`tcc_rag.search_query`).

O que o pesquisador perceberia se quebrasse: o enquadramento "um paciente com"
voltando ao vetor, a reescrita que falha virando falha de recuperação, ou o
`--query-rewrite` da linha de comando perdendo para o `.env`.
"""

import unittest

from tcc_rag.llm import LLMResponse
from tcc_rag.search_query import FALLBACK, OFF, REWRITE, SearchQuery, build_search_query, resolve_query_rewrite, strip_frame

QUESTION = "Me fale sobre um paciente com cetoacidose diabética."


class FakeLLM:
    """Um `LLMClient` que devolve um texto fixo, ou levanta, e guarda o que recebeu."""

    name = "fake"
    model = "fake-1"

    def __init__(self, text: str = "", error: Exception | None = None):
        self.text = text
        self.error = error
        self.calls: list[list[dict]] = []

    def complete(self, messages, temperature=0.1, max_tokens=4096):
        self.calls.append(messages)
        if self.error is not None:
            raise self.error
        return LLMResponse(text=self.text, model=self.model, finish_reason="end_turn")


class StripFrameTest(unittest.TestCase):
    def test_the_frame_goes_and_the_condition_stays_whole(self):
        # O protótipo comia o "a" de "apendicite" como artigo.
        self.assertEqual(strip_frame("Me fale sobre um paciente com apendicite."), "apendicite")

    def test_the_interface_frames_go_in_both_languages(self):
        cases = {
            "Tell me about a patient who had a heart attack.": "heart attack",
            "Me fale sobre um paciente que teve um AVC.": "AVC",
            "Tell me about a patient with appendicitis.": "appendicitis",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(strip_frame(question), expected)

    def test_a_question_without_frame_keeps_its_words(self):
        self.assertEqual(
            strip_frame("Quais pacientes com cirrose tiveram ascite?"),
            "Quais pacientes com cirrose tiveram ascite",
        )


class BuildSearchQueryTest(unittest.TestCase):
    def test_the_rewrite_is_the_search_query(self):
        llm = FakeLLM(text="diabetic ketoacidosis")

        query = build_search_query(QUESTION, llm)

        self.assertEqual(query.text, "diabetic ketoacidosis")
        self.assertEqual(query.source, REWRITE)

    def test_only_the_question_goes_to_the_llm(self):
        llm = FakeLLM(text="diabetic ketoacidosis")

        build_search_query(QUESTION, llm)

        (messages,) = llm.calls
        self.assertEqual([m["content"] for m in messages if m["role"] == "user"], [QUESTION])

    def test_a_provider_error_falls_back_to_the_question_without_frame(self):
        llm = FakeLLM(error=RuntimeError("503 Service Unavailable"))

        query = build_search_query(QUESTION, llm)

        self.assertEqual(query.text, "cetoacidose diabética")
        self.assertEqual(query.source, FALLBACK)

    def test_an_empty_rewrite_falls_back_to_the_question_without_frame(self):
        query = build_search_query(QUESTION, FakeLLM(text='  ""  '))

        self.assertEqual(query.text, "cetoacidose diabética")
        self.assertEqual(query.source, FALLBACK)

    def test_with_the_rewrite_off_the_search_query_is_the_question(self):
        llm = FakeLLM(text="diabetic ketoacidosis")

        query = build_search_query(QUESTION, llm, enabled=False)

        self.assertEqual(query, SearchQuery(QUESTION, OFF))
        self.assertEqual(llm.calls, [])


class ResolveQueryRewriteTest(unittest.TestCase):
    def test_on_by_default(self):
        self.assertEqual(resolve_query_rewrite(None, environ={}), "on")

    def test_the_env_decides_when_the_command_line_does_not(self):
        self.assertEqual(resolve_query_rewrite(None, environ={"QUERY_REWRITE": "off"}), "off")

    def test_the_command_line_wins_over_the_env(self):
        self.assertEqual(resolve_query_rewrite("on", environ={"QUERY_REWRITE": "off"}), "on")

    def test_an_empty_env_is_the_default(self):
        self.assertEqual(resolve_query_rewrite(None, environ={"QUERY_REWRITE": ""}), "on")

    def test_an_unknown_value_is_refused(self):
        with self.assertRaises(ValueError):
            resolve_query_rewrite(None, environ={"QUERY_REWRITE": "sim"})


if __name__ == "__main__":
    unittest.main()
