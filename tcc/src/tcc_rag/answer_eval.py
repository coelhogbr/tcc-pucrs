"""Avaliação da resposta: o modelo diz o que as fontes dizem?

Todas as outras métricas do projeto medem recuperação. Esta julga a resposta
gerada: um LLM-juiz quebra a resposta em afirmações e diz, de cada uma, se as
fontes a sustentam, não a sustentam ou a contradizem. Rodar o pipeline e gravar
o resultado fica em `scripts/answer_eval.py`.

Módulo puro: sem Mongo, sem torch, sem SDK — o juiz chega como `LLMClient`.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from tcc_rag.case_note import LANGUAGES, load_question_set
from tcc_rag.llm import LLMClient, generate

SUPPORTED = "supported"
UNSUPPORTED = "unsupported"
CONTRADICTED = "contradicted"
CLAIM_VERDICTS: tuple[str, ...] = (SUPPORTED, UNSUPPORTED, CONTRADICTED)

# A citação do estilo clínico: `[note_id#section]`, uma ou mais por afirmação.
_CITATION = re.compile(r"\[([^\[\]#]+#[^\[\]]+)\]")

# O prompt do juiz é versionado: mudar o texto abaixo pede subir a versão, e a
# versão vai para a procedência de cada execução, ao lado do hash do texto.
JUDGE_PROMPT_VERSION = "1"

JUDGE_INSTRUCTION = """You are auditing an answer produced by a retrieval-augmented system \
over de-identified MIMIC-IV discharge summaries. Judge the answer ONLY against the sources \
below, each headed by its [note_id#section] id; never use outside medical knowledge.

1. Split the answer into atomic claims: one checkable statement each, copied as close to the \
answer's wording as possible, keeping any [note_id#section] tag that follows it.
2. For each claim, give a verdict:
   - "supported": a source states it or directly implies it;
   - "unsupported": no source states it;
   - "contradicted": a source states the opposite.
3. For a supported or contradicted claim, "support" is the source id (note_id#section) that \
supports or contradicts it; for an unsupported claim it is null.
4. "says_insufficient" is true when the answer states that the context does not support an \
answer to the question, false otherwise.

Reply with JSON only, no prose and no code fence:
{"claims": [{"text": "...", "verdict": "supported|unsupported|contradicted", \
"support": "note_id#section or null", "reason": "one short sentence"}], \
"says_insufficient": false}"""


# O juiz roda num modelo maior que o gerador (`claude-sonnet-5`), para reduzir a
# auto-preferência. Sempre Anthropic: o juiz lê texto do MIMIC (DUA).
JUDGE_MODEL_ENV = "ANTHROPIC_JUDGE_MODEL"
DEFAULT_JUDGE_MODEL = "claude-opus-5-5"

# As 22 perguntas da nota do caso correta entram com este grupo; as demais vêm
# dos grupos de `eval/answer/questions.json`.
CASE_NOTE_GROUP = "case_note"


@dataclass(frozen=True)
class AnswerQuestion:
    """Uma pergunta do conjunto: o grupo de onde veio e se a condição está no acervo."""

    text: str
    language: str
    group: str
    in_corpus: bool


def load_answer_questions(case_note_data: dict, data: dict) -> list[AnswerQuestion]:
    """As 22 perguntas do modo caso e as dos grupos do conjunto, nessa ordem."""
    questions = [
        AnswerQuestion(q.text, q.language, CASE_NOTE_GROUP, True) for q in load_question_set(case_note_data)
    ]
    for group in data["groups"]:
        for q in group["questions"]:
            if q["language"] not in LANGUAGES:
                raise ValueError(f"{q['text']!r}: idioma {q['language']!r} fora de {LANGUAGES}")
            if any(q["text"] == seen.text for seen in questions):
                raise ValueError(f"{q['text']!r}: pergunta repetida")
            questions.append(AnswerQuestion(q["text"], q["language"], group["id"], group["in_corpus"]))
    return questions


def resolve_judge_model(cli: str | None, generator_model: str, environ: Mapping[str, str] = os.environ) -> str:
    """O modelo pedido na linha de comando; senão o da configuração; senão o padrão.

    Recusa o modelo do gerador: julgar o próprio texto é a auto-preferência que
    o juiz separado existe para evitar.
    """
    model = (cli or environ.get(JUDGE_MODEL_ENV) or DEFAULT_JUDGE_MODEL).strip()
    if model == generator_model:
        raise ValueError(f"o juiz ({model}) é o mesmo modelo do gerador; escolha outro com --judge-model ou {JUDGE_MODEL_ENV}.")
    return model


class JudgeOutputError(ValueError):
    """O juiz respondeu algo que não dá para contar. Vira erro, nunca nota zero."""


@dataclass(frozen=True)
class Claim:
    """Uma afirmação da resposta, com o veredito do juiz."""

    text: str
    verdict: str
    support: str | None
    reason: str

    @property
    def cited(self) -> tuple[str, ...]:
        return tuple(m.strip() for m in _CITATION.findall(self.text))

    @property
    def citation_correct(self) -> bool | None:
        """Se a seção citada é a que sustenta a afirmação; `None` sem citação.

        Ser sustentada por alguma fonte não basta: a citação promete ao leitor
        que a seção apontada diz aquilo.
        """
        if not self.cited:
            return None
        return self.verdict == SUPPORTED and self.support in self.cited


@dataclass(frozen=True)
class AnswerJudgement:
    """O julgamento de uma resposta: as afirmações e se ela diz que o contexto não basta."""

    claims: list[Claim]
    says_insufficient: bool

    @property
    def faithfulness(self) -> float | None:
        """Sustentadas / total; `None` sem afirmação — nada a sustentar não é 0% nem 100%."""
        if not self.claims:
            return None
        return sum(c.verdict == SUPPORTED for c in self.claims) / len(self.claims)


def judge_messages(question: str, answer: str, sources: Mapping[str, str]) -> list[dict]:
    context = "\n\n---\n\n".join(f"[{source_id}]\n{text.strip()}" for source_id, text in sources.items())
    user = f"Question: {question}\n\nSources:\n\n{context}\n\nAnswer to judge:\n\n{answer}"
    return [{"role": "system", "content": JUDGE_INSTRUCTION}, {"role": "user", "content": user}]


def judge_answer(judge: LLMClient, question: str, answer: str, sources: Mapping[str, str]) -> AnswerJudgement:
    """Julga a resposta contra as fontes, dadas como `note_id#section` -> texto.

    A saída do juiz é validada antes de contar: JSON que não parseia, veredito
    fora da lista ou seção que não está entre as fontes levantam
    `JudgeOutputError` — contar isso como afirmação não sustentada daria nota
    zero a uma resposta que ninguém julgou.
    """
    text = generate(judge, judge_messages(question, answer, sources)).text
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise JudgeOutputError(f"o juiz não devolveu JSON ({exc}): {text[:200]!r}") from exc
    return parse_judgement(data, sources)


def parse_judgement(data: object, sources: Mapping[str, str]) -> AnswerJudgement:
    """O julgamento na saída do juiz, ou `JudgeOutputError` dizendo o que está errado."""
    if not isinstance(data, dict) or not isinstance(data.get("claims"), list):
        raise JudgeOutputError(f"saída do juiz sem a lista 'claims': {str(data)[:200]!r}")
    if not isinstance(data.get("says_insufficient"), bool):
        raise JudgeOutputError(f"'says_insufficient' precisa ser booleano, veio {data.get('says_insufficient')!r}")
    claims = []
    for c in data["claims"]:
        if not isinstance(c, dict) or not str(c.get("text", "")).strip():
            raise JudgeOutputError(f"afirmação sem texto: {c!r}")
        verdict, support = c.get("verdict"), c.get("support")
        if verdict not in CLAIM_VERDICTS:
            raise JudgeOutputError(f"{c['text']!r}: veredito {verdict!r} fora de {CLAIM_VERDICTS}")
        if verdict != UNSUPPORTED and support not in sources:
            raise JudgeOutputError(f"{c['text']!r}: {verdict} por {support!r}, que não está entre as fontes")
        claims.append(Claim(c["text"].strip(), verdict, support if verdict != UNSUPPORTED else None, str(c.get("reason", ""))))
    return AnswerJudgement(claims, data["says_insufficient"])


@dataclass(frozen=True)
class Tally:
    correct: int
    total: int


@dataclass(frozen=True)
class Scoreboard:
    """O placar de um recorte das respostas.

    `faithfulness` é a média da fidelidade das respostas que têm afirmação;
    `citation` conta as afirmações com citação; `insufficient` conta as
    respostas que dizem que o contexto não sustenta exatamente quando a
    pergunta está fora do acervo.
    """

    answers: int
    faithfulness: float | None
    citation: Tally
    insufficient: Tally


def reviewed_claim(c: dict) -> Claim:
    """A afirmação com o veredito que conta: o do pesquisador, se revisou; senão, o do juiz.

    A revisão traz o veredito, a seção que sustenta (quando muda) e a
    justificativa, obrigatória: virar o juiz sem dizer por quê não se audita.
    """
    review = c.get("review")
    if review is None:
        return Claim(c["text"], c["verdict"], c.get("support"), c.get("reason", ""))
    if review.get("verdict") not in CLAIM_VERDICTS:
        raise ValueError(f"{c['text']!r}: veredito da revisão {review.get('verdict')!r} fora de {CLAIM_VERDICTS}")
    if not str(review.get("reason", "")).strip():
        raise ValueError(f"{c['text']!r}: revisão sem justificativa")
    support = None if review["verdict"] == UNSUPPORTED else review.get("support", c.get("support"))
    return Claim(c["text"], review["verdict"], support, review["reason"])


def row_judgement(r: dict) -> AnswerJudgement:
    """O julgamento gravado numa linha do arquivo, com as revisões do pesquisador."""
    return AnswerJudgement([reviewed_claim(c) for c in r["claims"]], r["says_insufficient"])


def score(rows: Sequence[dict]) -> Scoreboard:
    """O placar das linhas de uma execução."""
    judgements = [row_judgement(r) for r in rows]
    faithful = [j.faithfulness for j in judgements if j.faithfulness is not None]
    citations = [c.citation_correct for j in judgements for c in j.claims if c.citation_correct is not None]
    return Scoreboard(
        answers=len(rows),
        faithfulness=sum(faithful) / len(faithful) if faithful else None,
        citation=Tally(sum(citations), len(citations)),
        insufficient=Tally(sum(j.says_insufficient != r["in_corpus"] for r, j in zip(rows, judgements)), len(rows)),
    )


def score_by(rows: Sequence[dict], field: str) -> dict[str, Scoreboard]:
    """O placar de cada valor de `field` (`language`, `mode`), na ordem em que aparecem."""
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r[field], []).append(r)
    return {value: score(group) for value, group in groups.items()}


@dataclass(frozen=True)
class Agreement:
    """Concordância juiz × pesquisador numa amostra de afirmações."""

    agreed: int
    total: int
    kappa: float | None

    @property
    def percent(self) -> float:
        return self.agreed / self.total


def agreement(pairs: Sequence[tuple[str, str]]) -> Agreement:
    """Concordância e kappa de Cohen entre pares (veredito do juiz, do pesquisador).

    O kappa desconta a concordância que o acaso daria com as mesmas proporções
    de cada veredito. Fica indefinido (`None`) quando o acaso já concorda em
    tudo — os dois só disseram uma coisa, e a mesma.
    """
    if not pairs:
        raise ValueError("concordância de uma amostra vazia")
    total = len(pairs)
    agreed = sum(j == r for j, r in pairs)
    judge, researcher = Counter(j for j, _ in pairs), Counter(r for _, r in pairs)
    chance = sum(judge[v] * researcher[v] for v in judge) / total**2
    kappa = None if chance == 1 else (agreed / total - chance) / (1 - chance)
    return Agreement(agreed, total, kappa)
