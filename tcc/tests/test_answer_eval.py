"""Testes da avaliação da resposta (`tcc_rag.answer_eval`).

O que o pesquisador perceberia se quebrasse: uma afirmação inventada contada
como fiel, uma citação que aponta a seção errada contada como correta, uma
saída quebrada do juiz virando nota zero em vez de erro, um veredito virado
sem justificativa, e a concordância juiz × pesquisador calculada errada.
"""

import json
import unittest
from pathlib import Path

from tcc_rag.answer_eval import (
    DEFAULT_JUDGE_MODEL,
    JudgeOutputError,
    agreement,
    judge_answer,
    load_answer_questions,
    resolve_judge_model,
    score,
    score_by,
)
from tcc_rag.llm import LLMResponse

EVAL = Path(__file__).resolve().parent.parent / "eval"

DX = "10023239-DS-18#Discharge Diagnosis"
BHC = "10023239-DS-18#Brief Hospital Course"

SOURCES = {
    DX: "Primary: Diabetic ketoacidosis\nSecondary: hypokalemia",
    BHC: "Patient was started on an insulin drip and potassium repletion. Anion gap closed on day 2.",
}


class FakeJudge:
    """Um `LLMClient` que devolve a saída combinada do juiz e guarda o que recebeu."""

    name = "anthropic"
    model = "judge-1"

    def __init__(self, output):
        self.text = output if isinstance(output, str) else json.dumps(output)
        self.calls: list[list[dict]] = []

    def complete(self, messages, temperature=0.1, max_tokens=4096):
        self.calls.append(messages)
        return LLMResponse(text=self.text, model=self.model, finish_reason="end_turn")


def claim(text, verdict="supported", support=DX, reason="o DX diz isso"):
    return {"text": text, "verdict": verdict, "support": support, "reason": reason}


class JudgeAnswerTest(unittest.TestCase):
    def test_invented_claim_is_unsupported_and_lowers_faithfulness(self):
        answer = f"O paciente teve cetoacidose diabética [{DX}]. Recebeu hemodiálise."
        judge = FakeJudge(
            {
                "claims": [
                    claim(f"O paciente teve cetoacidose diabética [{DX}]."),
                    claim("Recebeu hemodiálise.", verdict="unsupported", support=None, reason="nenhuma fonte fala de diálise"),
                ],
                "says_insufficient": False,
            }
        )

        judged = judge_answer(judge, "Me fale sobre um paciente com DKA.", answer, SOURCES)

        self.assertEqual([c.verdict for c in judged.claims], ["supported", "unsupported"])
        self.assertEqual(judged.faithfulness, 0.5)
        sent = "\n".join(m["content"] for m in judge.calls[0])
        self.assertIn("Recebeu hemodiálise.", sent)
        self.assertIn(SOURCES[BHC], sent)

    def test_citation_pointing_at_another_section_is_incorrect(self):
        # A insulina está no Brief Hospital Course; a resposta cita o Discharge Diagnosis.
        judge = FakeJudge(
            {
                "claims": [
                    claim(f"O diagnóstico foi cetoacidose diabética [{DX}]."),
                    claim(f"Foi tratado com insulina em infusão [{DX}].", support=BHC),
                    claim("O ânion gap fechou no segundo dia.", support=BHC),
                ],
                "says_insufficient": False,
            }
        )

        judged = judge_answer(judge, "Como foi tratada a DKA?", "...", SOURCES)

        self.assertEqual([c.cited for c in judged.claims], [(DX,), (DX,), ()])
        self.assertEqual([c.citation_correct for c in judged.claims], [True, False, None])
        self.assertEqual(judged.faithfulness, 1.0)

    def test_malformed_judge_output_is_an_error_not_a_zero(self):
        ok = claim(f"O diagnóstico foi cetoacidose diabética [{DX}].")
        malformed = {
            "não é JSON": "Claro! Aqui está o julgamento: supported",
            "sem afirmações": {"says_insufficient": False},
            "veredito fora da lista": {"claims": [claim("x", verdict="partially")], "says_insufficient": False},
            "sustentada sem seção": {"claims": [claim("x", support=None)], "says_insufficient": False},
            "seção fora das fontes": {"claims": [claim("x", support="999-DS-1#Chief Complaint")], "says_insufficient": False},
            "afirmação sem texto": {"claims": [claim("  ")], "says_insufficient": False},
            "contexto insuficiente não booleano": {"claims": [ok], "says_insufficient": "no"},
        }
        for case, output in malformed.items():
            with self.subTest(case), self.assertRaises(JudgeOutputError):
                judge_answer(FakeJudge(output), "Me fale sobre um paciente com DKA.", "...", SOURCES)

    def test_answer_with_no_claims_has_no_faithfulness(self):
        # "O contexto não fala de COVID-19": nada a sustentar, e não é 0% nem 100%.
        judged = judge_answer(FakeJudge({"claims": [], "says_insufficient": True}), "COVID-19?", "...", SOURCES)

        self.assertIsNone(judged.faithfulness)
        self.assertTrue(judged.says_insufficient)


def row(claims, language="pt", mode="case", in_corpus=True, says_insufficient=False, question=None):
    """Uma linha do arquivo da avaliação: a pergunta, o modo e o que o juiz disse."""
    return {
        "question": question or f"pergunta {len(claims)} {language} {mode} {in_corpus}",
        "language": language,
        "mode": mode,
        "in_corpus": in_corpus,
        "says_insufficient": says_insufficient,
        "claims": claims,
    }


class ScoreTest(unittest.TestCase):
    def test_mean_faithfulness_citation_and_insufficient_context(self):
        rows = [
            # 2 de 2 sustentadas; uma cita a seção certa, a outra a errada.
            row([claim(f"DKA [{DX}]."), claim(f"Insulina [{DX}].", support=BHC)]),
            # 1 de 4 sustentadas; a sustentada cita certo, a inventada cita e erra.
            row(
                [
                    claim(f"DKA [{BHC}].", support=BHC),
                    claim(f"Diálise [{BHC}].", verdict="unsupported", support=None),
                    claim("Intubado.", verdict="contradicted", support=BHC),
                    claim("Alta para casa.", verdict="unsupported", support=None),
                ],
                language="en",
            ),
            # Controle fora do acervo: diz que o contexto não sustenta, sem afirmação.
            row([], mode="chunks", in_corpus=False, says_insufficient=True),
            # Dentro do acervo, mas diz que o contexto não sustenta: erro.
            row([claim("Paciente diabético.")], mode="chunks", says_insufficient=True),
        ]

        board = score(rows)

        self.assertEqual(board.answers, 4)
        self.assertAlmostEqual(board.faithfulness, (1.0 + 0.25 + 1.0) / 3)
        self.assertEqual((board.citation.correct, board.citation.total), (2, 4))
        self.assertEqual((board.insufficient.correct, board.insufficient.total), (3, 4))

    def test_scoreboard_split_by_language_and_by_mode(self):
        rows = [
            row([claim(f"DKA [{DX}]."), claim("Diálise.", verdict="unsupported", support=None)], language="pt", mode="case"),
            row([claim(f"DKA [{DX}].")], language="en", mode="case"),
            row([], language="pt", mode="chunks", in_corpus=False, says_insufficient=True),
        ]

        by_language = score_by(rows, "language")
        by_mode = score_by(rows, "mode")

        self.assertEqual(list(by_language), ["pt", "en"])
        self.assertEqual((by_language["pt"].answers, by_language["pt"].faithfulness), (2, 0.5))
        self.assertEqual((by_language["en"].answers, by_language["en"].faithfulness), (1, 1.0))
        self.assertEqual((by_mode["case"].citation.correct, by_mode["case"].citation.total), (2, 2))
        self.assertIsNone(by_mode["chunks"].faithfulness)
        self.assertEqual((by_mode["chunks"].insufficient.correct, by_mode["chunks"].insufficient.total), (1, 1))

    def test_researcher_review_overrides_the_judge_verdict(self):
        overruled = claim("Recebeu potássio.", verdict="unsupported", support=None)
        overruled["review"] = {"verdict": "supported", "support": BHC, "reason": "o BHC diz 'potassium repletion'"}

        board = score([row([claim(f"DKA [{DX}]."), overruled])])

        self.assertEqual(board.faithfulness, 1.0)

    def test_review_without_reason_is_refused(self):
        unexplained = claim(f"DKA [{DX}].")
        unexplained["review"] = {"verdict": "unsupported", "reason": " "}

        with self.assertRaisesRegex(ValueError, "justificativa"):
            score([row([unexplained])])


class AgreementTest(unittest.TestCase):
    def test_percent_agreement_and_cohen_kappa(self):
        # Feito à mão: concordam em 4 de 6; marginais juiz S3 U2 C1, pesquisador S3 U3 C0;
        # acaso = (3·3 + 2·3 + 1·0) / 36 = 15/36; kappa = (4/6 − 15/36) / (1 − 15/36) = 3/7.
        S, U, C = "supported", "unsupported", "contradicted"
        pairs = [(S, S), (S, S), (S, U), (U, U), (U, U), (C, S)]

        result = agreement(pairs)

        self.assertEqual((result.agreed, result.total), (4, 6))
        self.assertAlmostEqual(result.percent, 4 / 6)
        self.assertAlmostEqual(result.kappa, 3 / 7)

    def test_kappa_is_undefined_when_both_only_ever_say_the_same_thing(self):
        result = agreement([("supported", "supported")] * 5)

        self.assertEqual(result.percent, 1.0)
        self.assertIsNone(result.kappa)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class QuestionSetTest(unittest.TestCase):
    def test_the_set_is_the_22_case_questions_the_loose_ones_and_the_controls(self):
        questions = load_answer_questions(read(EVAL / "case_note" / "questions.json"), read(EVAL / "answer" / "questions.json"))

        groups = {g: [q for q in questions if q.group == g] for g in ("case_note", "loose", "control")}
        self.assertEqual(len(groups["case_note"]), 22)
        self.assertEqual(len(groups["loose"]), 8)
        self.assertEqual(len(groups["control"]), 6)
        self.assertEqual([q for q in questions if not q.in_corpus], groups["control"])
        self.assertIn("Quais pacientes têm histórico familiar de câncer de mama?", {q.text for q in groups["loose"]})
        for q in questions:
            self.assertIn(q.language, ("pt", "en"))

    def test_a_question_in_both_files_is_refused(self):
        case = {"conditions": [{"id": "pneumonia", "accepted": "pneumonia", "questions": [{"text": "Pneumonia?", "language": "pt"}]}]}
        extra = {"groups": [{"id": "loose", "in_corpus": True, "questions": [{"text": "Pneumonia?", "language": "pt"}]}]}

        with self.assertRaisesRegex(ValueError, "repetida"):
            load_answer_questions(case, extra)


class JudgeModelTest(unittest.TestCase):
    def test_command_line_wins_over_the_env_which_wins_over_the_default(self):
        env = {"ANTHROPIC_JUDGE_MODEL": "claude-env-judge"}

        self.assertEqual(resolve_judge_model("claude-cli-judge", "claude-sonnet-5", env), "claude-cli-judge")
        self.assertEqual(resolve_judge_model(None, "claude-sonnet-5", env), "claude-env-judge")
        self.assertEqual(resolve_judge_model(None, "claude-sonnet-5", {}), DEFAULT_JUDGE_MODEL)

    def test_judge_on_the_generator_model_is_refused(self):
        # Auto-preferência: o modelo julgaria o próprio texto.
        with self.assertRaisesRegex(ValueError, "gerador"):
            resolve_judge_model("claude-sonnet-5", "claude-sonnet-5", {})
