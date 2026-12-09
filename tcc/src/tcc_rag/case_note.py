"""Nota do caso correta: a nota que o modo caso escolhe é de um paciente com a
condição perguntada?

O modo caso consome uma nota só, e nenhuma outra métrica do projeto a olha: o
A/B mede o MRR da nota-alvo em consultas técnicas e a consulta julgada mede
precisão@10 de seções. Esta mede a escolha, com perguntas no formato da
interface — "Me fale sobre um paciente com pneumonia." —, em português e em
inglês.

O conjunto vive em `eval/case_note/questions.json`: cada condição traz as suas
perguntas e uma regex de termos aceitos. O juiz é automático: a regex casa no
Discharge Diagnosis ou no Chief Complaint da nota escolhida. Buscar e escolher
a nota fica em `scripts/case_note.py`.

Módulo puro: sem Mongo, sem torch.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Onde o juiz procura a condição: o veredito da internação e o motivo dela. Um
# termo no histórico não basta — é o paciente de outra internação.
JUDGED_SECTIONS: tuple[str, ...] = ("Discharge Diagnosis", "Chief Complaint")

LANGUAGES: tuple[str, ...] = ("pt", "en")

CORRECT = "correct"
WRONG = "wrong"
VERDICTS: tuple[str, ...] = (CORRECT, WRONG)


@dataclass(frozen=True)
class CaseQuestion:
    """Uma pergunta do conjunto, com a condição e os termos que a aceitam."""

    text: str
    language: str
    condition: str
    accepted: re.Pattern[str]


def load_question_set(data: dict) -> list[CaseQuestion]:
    """As perguntas de `questions.json`, na ordem do arquivo; recusa o que não dá para medir."""
    questions: list[CaseQuestion] = []
    for condition in data["conditions"]:
        try:
            accepted = re.compile(condition["accepted"], re.IGNORECASE)
        except re.error as exc:
            raise ValueError(f"{condition['id']}: regex de termos aceitos inválida ({exc})") from exc
        for q in condition["questions"]:
            if q["language"] not in LANGUAGES:
                raise ValueError(f"{q['text']!r}: idioma {q['language']!r} fora de {LANGUAGES}")
            if any(q["text"] == seen.text for seen in questions):
                raise ValueError(f"{q['text']!r}: pergunta repetida")
            questions.append(CaseQuestion(q["text"], q["language"], condition["id"], accepted))
    return questions


def judge(question: CaseQuestion, sections: Mapping[str, str]) -> bool:
    """Se a nota escolhida, dada como seção -> texto, é de um paciente com a condição."""
    return any(question.accepted.search(sections.get(name, "")) for name in JUDGED_SECTIONS)


def carry_reviews(rows: Sequence[dict], previous: Sequence[dict]) -> list[dict]:
    """As linhas desta execução com a revisão da anterior, quando a nota escolhida é a mesma.

    A justificativa do pesquisador fala de uma nota: se a busca agora escolhe
    outra, a revisão não vale, e a pergunta volta a pedir revisão.
    """
    reviews = {(r["question"], r["note_id"]): r["review"] for r in previous if "review" in r}
    carried = []
    for r in rows:
        r = dict(r)
        review = reviews.get((r["question"], r["note_id"]))
        if review is not None:
            r["review"] = review
        carried.append(r)
    return carried


@dataclass(frozen=True)
class Tally:
    correct: int
    total: int


@dataclass(frozen=True)
class Scoreboard:
    """O placar de uma execução: total, por idioma e os ❌ que ainda pedem revisão."""

    correct: int
    total: int
    pt: Tally
    en: Tally
    pending: list[str]


def verdict(r: dict) -> str:
    """O veredito que conta: o do pesquisador, se revisou; senão, o do juiz."""
    if r["judge"] not in VERDICTS:
        raise ValueError(f"{r['question']!r}: veredito do juiz {r['judge']!r} fora de {VERDICTS}")
    review = r.get("review")
    if review is None:
        return r["judge"]
    if r["judge"] != WRONG:
        raise ValueError(f"{r['question']!r}: revisão de um veredito {r['judge']!r}; só o ❌ sobe para revisão")
    if review.get("verdict") not in VERDICTS:
        raise ValueError(f"{r['question']!r}: veredito da revisão {review.get('verdict')!r} fora de {VERDICTS}")
    if not str(review.get("reason", "")).strip():
        raise ValueError(f"{r['question']!r}: revisão sem justificativa")
    return review["verdict"]


def score(rows: Sequence[dict]) -> Scoreboard:
    """O placar das linhas de uma execução; recusa revisão malformada."""
    verdicts = [(r, verdict(r) == CORRECT) for r in rows]

    def tally(language: str) -> Tally:
        hits = [ok for r, ok in verdicts if r["language"] == language]
        return Tally(sum(hits), len(hits))

    return Scoreboard(
        correct=sum(ok for _, ok in verdicts),
        total=len(verdicts),
        pt=tally("pt"),
        en=tally("en"),
        pending=[r["question"] for r in rows if r["judge"] == WRONG and "review" not in r],
    )
