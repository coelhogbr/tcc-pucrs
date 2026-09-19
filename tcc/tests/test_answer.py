"""Testes do modulo puro de montagem da resposta (`tcc_rag.answer`).

Comportamento externo observavel: dado o texto do modelo e uma lista de secoes
recuperadas, qual payload sai. Nada de Mongo, rede ou chave de API.
"""

import re
import unittest

from tcc_rag.answer import (
    GENERATION,
    RETRIEVAL,
    build_answer,
    choose_case_note,
    failure_answer,
    no_results_answer,
    split_answer,
)

# Remocao de tag independente da producao: a invariante nao pode se apoiar na
# funcao que ela verifica.
_ANY_TAG = re.compile(r"\[[^\]]*\]")
from tcc_rag.retrieval import RetrievedChunk


def chunk(section: str, score: float, note_id: str = "10000032-DS-21", text: str = "trecho") -> RetrievedChunk:
    """RetrievedChunk com os campos que a montagem usa; o resto e preenchimento."""
    return RetrievedChunk(
        note_id=note_id,
        subject_id=10000032,
        section=section,
        section_order=1,
        text=text,
        char_count=len(text),
        score=score,
    )


class SplitAnswerTest(unittest.TestCase):
    def test_splits_opening_bullets_and_closing(self):
        out = split_answer(
            "O paciente foi internado por insuficiencia cardiaca.\n"
            "\n"
            "- Diagnostico: insuficiencia cardiaca descompensada\n"
            "- Alta apos sete dias\n"
            "\n"
            "O contexto nao cobre o seguimento ambulatorial."
        )

        self.assertEqual(out["text"], "O paciente foi internado por insuficiencia cardiaca.")
        self.assertEqual(
            out["bullets"],
            [
                {"label": "Diagnostico", "text": "insuficiencia cardiaca descompensada"},
                {"label": "", "text": "Alta apos sete dias"},
            ],
        )
        self.assertEqual(out["closing"], "O contexto nao cobre o seguimento ambulatorial.")

    def test_multiline_opening_becomes_one_paragraph(self):
        out = split_answer("Primeira linha.\nSegunda linha.\n\n- Um achado")

        self.assertEqual(out["text"], "Primeira linha. Segunda linha.")
        self.assertEqual(out["closing"], "")

    def test_answer_without_bullets_goes_whole_into_text(self):
        out = split_answer("Uma resposta curta, em prosa corrida, sem nenhuma lista.")

        self.assertEqual(out["text"], "Uma resposta curta, em prosa corrida, sem nenhuma lista.")
        self.assertEqual(out["bullets"], [])
        self.assertEqual(out["closing"], "")

    def test_accepted_bullet_markers(self):
        for line, expected in (
            ("- travessao", "travessao"),
            ("* asterisco", "asterisco"),
            ("• ponto", "ponto"),
            ("1. numero com ponto", "numero com ponto"),
            ("2) numero com parentese", "numero com parentese"),
        ):
            with self.subTest(line=line):
                out = split_answer(f"Abertura.\n{line}")
                self.assertEqual(out["bullets"], [{"label": "", "text": expected}])

    def test_label_longer_than_the_limit_is_not_a_label(self):
        label = "Um rotulo bem mais longo do que quarenta caracteres"
        out = split_answer(f"- {label}: detalhe")

        self.assertEqual(out["bullets"], [{"label": "", "text": f"{label}: detalhe"}])

    def test_emphasis_and_heading_markdown_leave_the_text(self):
        out = split_answer("## Resumo\nO paciente tem **diabetes** e *hipertensao*.")

        self.assertEqual(out["text"], "Resumo O paciente tem diabetes e hipertensao.")


class CitationTest(unittest.TestCase):
    """A remocao de citacao opera sobre a tag e devolve a linha limpa."""

    def test_clinical_style_with_a_citation_on_every_line_keeps_the_bullets(self):
        out = split_answer(
            "O paciente de 52 anos internou por descompensacao [10000032-DS-21#Brief Hospital Course].\n"
            "\n"
            "- Diagnostico: insuficiencia cardiaca [10000032-DS-21#Discharge Diagnosis]\n"
            "- Sodio: 128 mEq/L na admissao [10000032-DS-21#Pertinent Results]\n"
            "- Alta apos sete dias [10000032-DS-21#Brief Hospital Course]\n"
            "\n"
            "O contexto nao cobre o seguimento [10000032-DS-21#Discharge Instructions].",
            style="clinical",
        )

        self.assertEqual(len(out["bullets"]), 3)
        self.assertEqual(
            [b["label"] for b in out["bullets"]],
            ["Diagnostico", "Sodio", ""],
        )
        self.assertIn("insuficiencia cardiaca", out["bullets"][0]["text"])
        self.assertIn("128 mEq/L", out["bullets"][1]["text"])
        self.assertIn("Alta apos sete dias", out["bullets"][2]["text"])

    def test_plain_style_strips_the_tag_and_keeps_the_line(self):
        out = split_answer(
            "O paciente internou por falta de ar [10000032-DS-21#Chief Complaint].\n"
            "\n"
            "- Causa: o coracao nao bombeava bem [10000032-DS-21#Discharge Diagnosis]\n"
            "\n"
            "Nada no contexto fala do seguimento [10000032-DS-21#Discharge Instructions].",
            style="plain",
        )

        self.assertEqual(out["text"], "O paciente internou por falta de ar.")
        self.assertEqual(
            out["bullets"],
            [{"label": "Causa", "text": "o coracao nao bombeava bem"}],
        )
        self.assertEqual(out["closing"], "Nada no contexto fala do seguimento.")

    def test_clinical_style_keeps_the_tag_in_the_body(self):
        out = split_answer(
            "O paciente internou por falta de ar [10000032-DS-21#Chief Complaint].\n"
            "\n"
            "- Causa: insuficiencia cardiaca [10000032-DS-21#Discharge Diagnosis]\n"
            "\n"
            "O contexto nao cobre o seguimento [10000032-DS-21#Discharge Instructions].",
            style="clinical",
        )

        self.assertEqual(
            out["text"],
            "O paciente internou por falta de ar [10000032-DS-21#Chief Complaint].",
        )
        self.assertEqual(
            out["bullets"],
            [{"label": "Causa", "text": "insuficiencia cardiaca [10000032-DS-21#Discharge Diagnosis]"}],
        )
        self.assertEqual(
            out["closing"],
            "O contexto nao cobre o seguimento [10000032-DS-21#Discharge Instructions].",
        )


class WholeAnswerTest(unittest.TestCase):
    """Todo o texto do modelo chega ao payload, qualquer que seja o formato."""

    def test_answer_starting_with_bullets_has_no_opening(self):
        out = split_answer(
            "- Diagnostico: insuficiencia cardiaca\n"
            "- Sodio: 128 mEq/L\n"
            "\n"
            "O contexto nao cobre o seguimento."
        )

        self.assertEqual(out["text"], "")
        self.assertEqual(
            out["bullets"],
            [
                {"label": "Diagnostico", "text": "insuficiencia cardiaca"},
                {"label": "Sodio", "text": "128 mEq/L"},
            ],
        )
        self.assertEqual(out["closing"], "O contexto nao cobre o seguimento.")

    def test_two_bullet_blocks_split_by_prose_lose_no_bullet(self):
        """Nenhum bullet se perde; a prosa do meio desce para o encerramento.

        Limitacao conhecida do contrato de tres campos (`text`/`bullets`/
        `closing`), que o front-end depende e a spec manda preservar: ele nao
        representa prosa intercalada entre dois blocos de bullets.
        """
        out = split_answer(
            "Dois eixos aparecem no caso.\n"
            "\n"
            "- Cardiaco: insuficiencia descompensada\n"
            "- Renal: creatinina 2,1 mg/dL\n"
            "\n"
            "No segundo dia o quadro metabolico entrou em cena.\n"
            "\n"
            "- Sodio: 128 mEq/L\n"
            "- Potassio: 5,4 mEq/L\n"
            "\n"
            "O contexto nao cobre o seguimento."
        )

        self.assertEqual(out["text"], "Dois eixos aparecem no caso.")
        self.assertEqual(
            out["bullets"],
            [
                {"label": "Cardiaco", "text": "insuficiencia descompensada"},
                {"label": "Renal", "text": "creatinina 2,1 mg/dL"},
                {"label": "Sodio", "text": "128 mEq/L"},
                {"label": "Potassio", "text": "5,4 mEq/L"},
            ],
        )
        self.assertEqual(
            out["closing"],
            "No segundo dia o quadro metabolico entrou em cena. "
            "O contexto nao cobre o seguimento.",
        )

    def test_note_id_in_running_prose_does_not_drop_the_line(self):
        out = split_answer(
            "Entre as notas recuperadas, so a 10000032-DS-21 registra dialise.\n"
            "- Achado: dialise intermitente tres vezes por semana\n"
            "Fontes consultadas incluem a nota 10000032-DS-21.",
            style="plain",
        )

        self.assertEqual(
            out["text"], "Entre as notas recuperadas, so a 10000032-DS-21 registra dialise."
        )
        self.assertEqual(
            out["bullets"],
            [{"label": "Achado", "text": "dialise intermitente tres vezes por semana"}],
        )
        self.assertEqual(out["closing"], "Fontes consultadas incluem a nota 10000032-DS-21.")

    def test_no_model_content_is_discarded(self):
        """Invariante: toda palavra gerada pelo modelo reaparece no payload.

        Cobre os caminhos de montagem de uma so vez — abertura, bullets,
        encerramento, resposta sem estrutura — em vez de um caso por caminho.
        """
        answers = {
            "so prosa": "Uma resposta em prosa corrida, sem lista nenhuma.",
            "so bullets": "- Um achado\n- Outro achado",
            "abertura e bullets": "Abertura.\n- Um achado\n- Outro achado",
            "bullets e encerramento": "- Um achado\n\nEncerramento da resposta.",
            "citacao em toda linha": (
                "Abertura [10000032-DS-21#Chief Complaint].\n"
                "- Achado: relevante [10000032-DS-21#Discharge Diagnosis]\n"
                "Encerramento [10000032-DS-21#Brief Hospital Course]."
            ),
            "markdown e cabecalho": "## Resumo\n**Destaque** do caso.\n- Achado: `valor`",
            "nota citada em prosa": "A nota 10000032-DS-21 e a unica com dialise.",
        }
        for style in ("plain", "clinical"):
            for name, answer in answers.items():
                with self.subTest(style=style, answer=name):
                    out = split_answer(answer, style=style)
                    payload = " ".join(
                        [out["text"], out["closing"]]
                        + [f"{b['label']} {b['text']}" for b in out["bullets"]]
                    )
                    generated = answer if style == "clinical" else _ANY_TAG.sub(" ", answer)
                    for word in re.findall(r"\w+", generated):
                        self.assertRegex(payload, rf"\b{re.escape(word)}\b")

    def test_markdown_rule_does_not_become_text(self):
        out = split_answer("Abertura.\n\n---\n\n- Um achado\n\n***\n\nEncerramento.")

        self.assertEqual(out["text"], "Abertura.")
        self.assertEqual(out["bullets"], [{"label": "", "text": "Um achado"}])
        self.assertEqual(out["closing"], "Encerramento.")

    def test_bullet_that_was_only_a_citation_does_not_become_empty(self):
        out = split_answer(
            "Abertura.\n"
            "- Achado: relevante [10000032-DS-21#Discharge Diagnosis]\n"
            "- [10000032-DS-21#Pertinent Results]\n",
            style="plain",
        )

        self.assertEqual(out["bullets"], [{"label": "Achado", "text": "relevante"}])

    def test_markup_only_text_does_not_come_back_as_an_answer(self):
        out = split_answer("---\n===")

        self.assertEqual(out, {"text": "", "bullets": [], "closing": ""})


class BuildAnswerTest(unittest.TestCase):
    def test_payload_has_text_bullets_closing_and_sources(self):
        out = build_answer(
            "Abertura.\n- Achado: relevante\nEncerramento.",
            [chunk("Discharge Diagnosis", 0.912, text="Heart failure\nwith reduced EF")],
        )

        self.assertEqual(
            out,
            {
                "text": "Abertura.",
                "bullets": [{"label": "Achado", "text": "relevante"}],
                "closing": "Encerramento.",
                "incomplete": False,
                "sources": [
                    {
                        "title": "Discharge Diagnosis — 10000032-DS-21",
                        "meta": "MIMIC-IV discharge • Discharge Diagnosis • score 0.912",
                        "url": "#",
                        "snippet": "Heart failure with reduced EF",
                    }
                ],
            },
        )

    def test_source_snippet_is_cut_at_240_chars(self):
        out = build_answer("Resposta.", [chunk("Pertinent Results", 0.5, text="a" * 400)])

        self.assertEqual(out["sources"][0]["snippet"], "a" * 240)

    def test_without_retrieved_sections_the_payload_has_no_sources(self):
        out = build_answer("Resposta.", [])

        self.assertEqual(out["sources"], [])

    def test_empty_retrieval_payload_warns_and_has_no_sources(self):
        out = no_results_answer()

        self.assertEqual(out["bullets"], [])
        self.assertEqual(out["sources"], [])
        self.assertTrue(out["text"])

    def test_the_style_reaches_citation_removal(self):
        model_text = "Abertura [10000032-DS-21#Chief Complaint].\n- Achado: relevante [10000032-DS-21#Discharge Diagnosis]"

        plain = build_answer(model_text, [], style="plain")
        clinical = build_answer(model_text, [], style="clinical")

        self.assertEqual(plain["text"], "Abertura.")
        self.assertEqual(plain["bullets"], [{"label": "Achado", "text": "relevante"}])
        self.assertEqual(clinical["text"], "Abertura [10000032-DS-21#Chief Complaint].")
        self.assertEqual(
            clinical["bullets"],
            [{"label": "Achado", "text": "relevante [10000032-DS-21#Discharge Diagnosis]"}],
        )


class ChooseCaseNoteTest(unittest.TestCase):
    def test_discharge_diagnosis_wins_within_the_margin(self):
        best = chunk("History of Present Illness", 0.90, note_id="note-hpi")
        dx = chunk("Discharge Diagnosis", 0.88, note_id="note-dx")

        for score, expected in ((0.88, "note-dx"), (0.87, "note-dx"), (0.869, "note-hpi"), (0.50, "note-hpi")):
            with self.subTest(score=score):
                dx.score = score
                winner = choose_case_note([best, dx])
                self.assertEqual(winner.note_id, expected)

    def test_section_outside_the_current_case_does_not_anchor_the_answer(self):
        winner = choose_case_note(
            [
                chunk("Past Medical History", 0.95, note_id="note-past"),
                chunk("Brief Hospital Course", 0.80, note_id="note-course"),
            ]
        )

        self.assertEqual(winner.note_id, "note-course")

    def test_without_a_current_case_section_it_anchors_on_the_best_score(self):
        winner = choose_case_note(
            [
                chunk("Past Medical History", 0.95, note_id="note-past"),
                chunk("Family History", 0.80, note_id="note-family"),
            ]
        )

        self.assertEqual(winner.note_id, "note-past")

    def test_no_candidates_means_no_note(self):
        self.assertIsNone(choose_case_note([]))


class IncompleteAnswerTest(unittest.TestCase):
    """O motivo de parada do provider decide se a resposta sobe marcada."""

    def test_a_generation_cut_by_the_token_limit_is_marked_incomplete(self):
        for reason in ("length", "max_tokens"):
            with self.subTest(finish_reason=reason):
                out = build_answer("O paciente internou por", [], finish_reason=reason)

                self.assertTrue(out["incomplete"])

    def test_a_finished_generation_is_not_marked_incomplete(self):
        for reason in ("stop", "end_turn"):
            with self.subTest(finish_reason=reason):
                out = build_answer("Resposta inteira.", [], finish_reason=reason)

                self.assertFalse(out["incomplete"])

    def test_without_a_finish_reason_the_answer_is_not_marked_incomplete(self):
        """Nao saber que foi cortada nao e o mesmo que saber que foi."""
        out = build_answer("Resposta inteira.", [])

        self.assertFalse(out["incomplete"])

    def test_the_mark_does_not_change_the_rest_of_the_payload(self):
        model_text = "Abertura.\n- Achado: relevante\nEncerramento."
        chunks = [chunk("Discharge Diagnosis", 0.912)]

        cut = build_answer(model_text, chunks, finish_reason="length")
        whole = build_answer(model_text, chunks, finish_reason="stop")

        self.assertEqual(
            {k: v for k, v in cut.items() if k != "incomplete"},
            {k: v for k, v in whole.items() if k != "incomplete"},
        )


class FailureAnswerTest(unittest.TestCase):
    """Falhar na geracao nao apaga o que a recuperacao encontrou."""

    def test_a_generation_failure_keeps_the_retrieved_sections(self):
        chunks = [chunk("Discharge Diagnosis", 0.81), chunk("Chief Complaint", 0.77)]

        out = failure_answer(GENERATION, "O provider recusou a chamada.", chunks)

        self.assertEqual(len(out["sources"]), 2)
        self.assertEqual(out["sources"][0]["title"], "Discharge Diagnosis — 10000032-DS-21")

    def test_the_payload_names_the_stage_that_failed(self):
        """A UI distingue 'nao achei nada no corpus' de 'o provider recusou'."""
        generation = failure_answer(GENERATION, "429 sem tregua.", [chunk("Chief Complaint", 0.7)])
        retrieval = failure_answer(RETRIEVAL, "Mongo fora do ar.", [])

        self.assertEqual(generation["stage"], "generation")
        self.assertEqual(retrieval["stage"], "retrieval")
        self.assertNotEqual(generation["stage"], retrieval["stage"])

    def test_the_failure_reason_reaches_the_payload(self):
        out = failure_answer(GENERATION, "429 sem tregua.", [])

        self.assertIn("429 sem tregua.", out["error"])

    def test_a_failure_carries_no_answer_text(self):
        """Nada de texto inventado na bolha: o que falhou nao respondeu."""
        out = failure_answer(GENERATION, "429 sem tregua.", [chunk("Chief Complaint", 0.7)])

        self.assertEqual(out["text"], "")
        self.assertEqual(out["bullets"], [])

    def test_a_successful_answer_reports_no_failed_stage(self):
        out = build_answer("Uma resposta inteira.", [chunk("Chief Complaint", 0.7)])

        self.assertIsNone(out.get("stage"))


if __name__ == "__main__":
    unittest.main()
