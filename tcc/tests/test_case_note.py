"""Testes da métrica nota do caso correta (`tcc_rag.case_note`).

O que o pesquisador perceberia se quebrasse: uma pergunta da tela inicial
fora do conjunto, uma pergunta contada no idioma errado, a nota de um paciente
com a condição só no histórico contada como acerto, a revisão do pesquisador
perdida numa nova execução ou presa a uma nota que já não é a escolhida, e um
❌ virado em ✅ sem justificativa.
"""

import json
import unittest
from pathlib import Path

from tcc_rag.case_note import carry_reviews, judge, load_question_set, score

QUESTION_SET = Path(__file__).resolve().parent.parent / "eval" / "case_note" / "questions.json"

# As sugestões da tela inicial (`tcc-front-end/assets/mock-data.js`).
HOME_SCREEN = (
    "Me fale sobre um paciente que teve um ataque cardíaco.",
    "Me fale sobre um paciente com cetoacidose diabética.",
    "Me fale sobre um paciente com pneumonia.",
    "Me fale sobre um paciente com diverticulite.",
)


def question_set(**condition):
    entry = {
        "id": "pneumonia",
        "accepted": "pneumonia",
        "questions": [
            {"text": "Me fale sobre um paciente com pneumonia.", "language": "pt"},
            {"text": "Tell me about a patient with pneumonia.", "language": "en"},
        ],
    }
    entry.update(condition)
    return {"conditions": [entry]}


class QuestionSetTest(unittest.TestCase):
    def test_the_set_has_22_questions_with_the_home_screen_ones(self):
        questions = load_question_set(json.loads(QUESTION_SET.read_text(encoding="utf-8")))

        self.assertEqual(len(questions), 22)
        self.assertEqual(sum(q.language == "pt" for q in questions), 12)
        self.assertEqual(sum(q.language == "en" for q in questions), 10)
        self.assertEqual(len({q.condition for q in questions}), 10)
        self.assertLessEqual(set(HOME_SCREEN), {q.text for q in questions})

    def test_unknown_language_is_refused(self):
        data = question_set(questions=[{"text": "Erzähl mir von Lungenentzündung.", "language": "de"}])

        with self.assertRaisesRegex(ValueError, "de"):
            load_question_set(data)

    def test_invalid_accepted_terms_are_refused(self):
        with self.assertRaisesRegex(ValueError, "pneumonia"):
            load_question_set(question_set(accepted="(pneumonia"))

    def test_repeated_question_is_refused(self):
        repeated = {"text": "Tell me about a patient with pneumonia.", "language": "en"}

        with self.assertRaisesRegex(ValueError, "repetida"):
            load_question_set(question_set(questions=[repeated, repeated]))


class JudgeTest(unittest.TestCase):
    def setUp(self):
        self.dka = load_question_set(
            question_set(
                id="cetoacidose_diabetica",
                accepted=r"ketoacidosis|\bdka\b",
                questions=[{"text": "Me fale sobre um paciente com cetoacidose diabética.", "language": "pt"}],
            )
        )[0]

    def test_condition_in_the_discharge_diagnosis_is_correct(self):
        note = {"Discharge Diagnosis": "Primary: Diabetic Ketoacidosis\nSecondary: hypokalemia"}

        self.assertTrue(judge(self.dka, note))

    def test_condition_in_the_chief_complaint_is_correct(self):
        self.assertTrue(judge(self.dka, {"Chief Complaint": "DKA"}))

    def test_condition_only_outside_dx_and_cc_is_wrong(self):
        # O `10246685-DS-7` da spec: dor abdominal pós-bariátrica, DKA só no histórico.
        note = {
            "Chief Complaint": "Patient admitted with nausea and oral intolerance.",
            "Discharge Diagnosis": "abdominal pain",
            "Past Medical History": "type 1 diabetes, prior DKA",
        }

        self.assertFalse(judge(self.dka, note))

    def test_term_inside_another_word_is_not_a_match(self):
        self.assertFalse(judge(self.dka, {"Discharge Diagnosis": "dkaplasia"}))


def row(question="Me fale sobre um paciente que teve um derrame.", language="pt", note_id="n1", judged="wrong", review=None):
    """Uma linha do arquivo da métrica: a pergunta, a nota escolhida e o veredito."""
    r = {
        "question": question,
        "language": language,
        "condition": "avc",
        "note_id": note_id,
        "section": "Discharge Diagnosis",
        "judge": judged,
    }
    if review is not None:
        r["review"] = review
    return r


FLIPPED = {"verdict": "correct", "reason": "DX diz 'left MCA territory ischemia': é AVC, a regex não pega"}


class CarryReviewsTest(unittest.TestCase):
    def test_review_survives_a_new_run_that_chose_the_same_note(self):
        rows = carry_reviews([row(note_id="n1")], previous=[row(note_id="n1", review=FLIPPED)])

        self.assertEqual(rows[0]["review"], FLIPPED)

    def test_review_is_dropped_when_the_chosen_note_changed(self):
        # A justificativa falava de outra nota: não vale para esta.
        rows = carry_reviews([row(note_id="n2")], previous=[row(note_id="n1", review=FLIPPED)])

        self.assertNotIn("review", rows[0])

    def test_review_of_another_question_does_not_leak(self):
        previous = [row(question="Tell me about a patient who had a stroke.", language="en", review=FLIPPED)]

        rows = carry_reviews([row()], previous=previous)

        self.assertNotIn("review", rows[0])


class ScoreTest(unittest.TestCase):
    def test_total_pt_and_en_count_the_flipped_wrong_as_correct(self):
        stroke_en = "Tell me about a patient who had a stroke."
        rows = [
            row(question="Me fale sobre um paciente que teve um AVC.", judged="correct"),
            row(review=FLIPPED),
            row(question=stroke_en, language="en"),
        ]

        board = score(rows)

        self.assertEqual((board.correct, board.total), (2, 3))
        self.assertEqual((board.pt.correct, board.pt.total), (2, 2))
        self.assertEqual((board.en.correct, board.en.total), (0, 1))
        self.assertEqual(board.pending, [stroke_en])

    def test_wrong_confirmed_by_the_researcher_is_no_longer_pending(self):
        confirmed = {"verdict": "wrong", "reason": "DX de pneumonia; o derrame é só antecedente"}

        board = score([row(review=confirmed)])

        self.assertEqual(board.correct, 0)
        self.assertEqual(board.pending, [])

    def test_flip_without_a_reason_is_refused(self):
        with self.assertRaisesRegex(ValueError, "justificativa"):
            score([row(review={"verdict": "correct", "reason": "  "})])

    def test_review_of_a_correct_verdict_is_refused(self):
        # A revisão existe para a regex que erra para menos; um ✅ não sobe para revisão.
        with self.assertRaisesRegex(ValueError, "derrame"):
            score([row(judged="correct", review={"verdict": "wrong", "reason": "motivo"})])

    def test_unknown_verdict_is_refused(self):
        with self.assertRaises(ValueError):
            score([row(review={"verdict": "maybe", "reason": "motivo"})])


if __name__ == "__main__":
    unittest.main()
