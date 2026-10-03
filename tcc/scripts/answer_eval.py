"""Avaliação da resposta: o modelo diz o que as fontes dizem?

Para cada pergunta de `eval/answer/questions.json` (as 22 da nota do caso
correta, as de seções soltas e os controles fora do acervo), roda o pipeline
como a API — consulta de busca, modo caso pelo mesmo gatilho
(`tcc_rag.pipeline`), política, braço e geração no estilo clínico, para haver
citação — e entrega a resposta e as fontes a um LLM-juiz (`tcc_rag.answer_eval`),
que a quebra em afirmações e julga cada uma: sustentada, não sustentada ou
contradita.

    HF_HUB_OFFLINE=1 python scripts/answer_eval.py
    HF_HUB_OFFLINE=1 python scripts/answer_eval.py --arm bge-m3@8192 --policy baseline --query-rewrite off
    HF_HUB_OFFLINE=1 python scripts/answer_eval.py --judge-model claude-opus-5-5

Gerador e juiz são sempre Anthropic — os dois leem texto do MIMIC, e a DUA não
admite a Groq —, em modelos diferentes: o gerador é o `ANTHROPIC_MODEL`
(`--llm-model` prevalece), o juiz o `ANTHROPIC_JUDGE_MODEL` (`--judge-model`
prevalece), e o script recusa o juiz no modelo do gerador.

Grava `eval/answer/<braço>_<política>_rewrite_<estado>_<data>.json`, um por
execução, com a procedência (braço, política, reescrita, estilo, modelo gerador,
modelo juiz, versão do prompt do juiz, seções buscáveis) e por pergunta o modo,
a consulta de busca, as fontes (só os ids), a resposta, as afirmações e os
vereditos. O placar traz fidelidade média, citação correta e contexto
insuficiente correto, no total, por idioma e por modo.

Revisão: o pesquisador pode acrescentar a uma afirmação
`"review": {"verdict": "supported", "support": "<note_id#section>", "reason": "..."}`;
o veredito revisado é o que conta, e a justificativa é obrigatória.

    python scripts/answer_eval.py --score eval/answer/<arquivo>.json

refaz o placar de um arquivo revisado, sem chamar nada.

Calibração do juiz pelo pesquisador, às cegas:

    python scripts/answer_eval.py --calibration-sheet eval/answer/<arquivo>.json -n 30
    # preencher "verdict" de cada linha da folha, sem olhar o arquivo de resultado
    python scripts/answer_eval.py --agreement eval/answer/calibration/<arquivo>.json

A folha sorteia afirmações (semente fixa) e leva a pergunta, a afirmação e os
ids das fontes, sem o veredito do juiz. `--agreement` compara a folha
preenchida com o juiz — % e kappa de Cohen — e grava a concordância no arquivo
de resultado.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tcc_rag.answer_eval import (  # noqa: E402
    CLAIM_VERDICTS,
    JUDGE_INSTRUCTION,
    JUDGE_PROMPT_VERSION,
    JudgeOutputError,
    Scoreboard,
    agreement,
    judge_answer,
    load_answer_questions,
    resolve_judge_model,
    score,
    score_by,
)
from tcc_rag.arms import add_arm_argument, resolve_arm  # noqa: E402
from tcc_rag.pipeline import CASE_CHOICES  # noqa: E402
from tcc_rag.policy import DEFAULT_POLICY, POLICIES, get_policy  # noqa: E402
from tcc_rag.search_query import add_query_rewrite_argument, resolve_query_rewrite  # noqa: E402
from tcc_rag.style import CLINICAL  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ANSWER_DIR = ROOT / "eval" / "answer"
CALIBRATION_DIR = ANSWER_DIR / "calibration"
QUESTION_SET = ANSWER_DIR / "questions.json"

CALIBRATION_SIZE = 30
CALIBRATION_SEED = 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arm_argument(p)
    p.add_argument(
        "--policy", choices=list(POLICIES), default=DEFAULT_POLICY.name, help="Política de recuperação."
    )
    add_query_rewrite_argument(p)
    p.add_argument("-k", type=int, default=8, help="Vizinhos fora do modo caso; o padrão é o da API.")
    p.add_argument("--num-candidates", type=int, default=200, help="Pool do ANN; o padrão é o da API.")
    p.add_argument("--case", choices=list(CASE_CHOICES), default="auto", help="Modo caso; o padrão é o da API.")
    p.add_argument("--lang", choices=["pt", "en"], default="pt", help="Idioma da resposta; o padrão é o da API.")
    p.add_argument("--llm-model", default=None, help="Modelo gerador (default: $ANTHROPIC_MODEL).")
    p.add_argument("--judge-model", default=None, help="Modelo juiz (default: $ANTHROPIC_JUDGE_MODEL).")
    p.add_argument("--score", default=None, help="Refaz o placar deste arquivo, sem chamar nada.")
    p.add_argument("--calibration-sheet", default=None, help="Sorteia a folha de calibração deste arquivo.")
    p.add_argument("-n", type=int, default=CALIBRATION_SIZE, help="Afirmações na folha de calibração.")
    p.add_argument("--agreement", default=None, help="Concordância juiz × pesquisador desta folha preenchida.")
    return p.parse_args()


def result_path(arm_name: str, policy_name: str, query_rewrite: str, now: datetime) -> Path:
    arm = re.sub(r"[^a-z0-9]+", "_", arm_name.lower()).strip("_")
    return ANSWER_DIR / f"{arm}_{policy_name}_rewrite_{query_rewrite}_{now:%Y%m%dT%H%M}.json"


def judge_prompt_sha() -> str:
    return hashlib.sha256(JUDGE_INSTRUCTION.encode("utf-8")).hexdigest()[:12]


def run(args: argparse.Namespace) -> int:
    from dotenv import load_dotenv
    from pymongo import MongoClient

    from tcc_rag.embeddings import load_embedder
    from tcc_rag.llm import ANTHROPIC, ProviderConfigError, generate, load_llm
    from tcc_rag.pipeline import retrieve_context
    from tcc_rag.prompt import build_messages
    from tcc_rag.retrieval import count_searchable
    from tcc_rag.search_query import build_search_query

    load_dotenv()
    arm = resolve_arm(args.arm)
    policy = get_policy(args.policy)
    try:
        query_rewrite = resolve_query_rewrite(args.query_rewrite)
        generator = load_llm(provider=ANTHROPIC, model=args.llm_model)
        judge = load_llm(provider=ANTHROPIC, model=resolve_judge_model(args.judge_model, generator.model))
    except (ValueError, ProviderConfigError) as exc:
        print(f"[X] {exc}", file=sys.stderr)
        return 2
    data = json.loads(QUESTION_SET.read_text(encoding="utf-8"))
    case_note_data = json.loads((ROOT / data["case_note"]).read_text(encoding="utf-8"))
    questions = load_answer_questions(case_note_data, data)
    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    coll = MongoClient(uri, serverSelectionTimeoutMS=5_000)[os.environ.get("MONGO_DB", "tcc_rag")]["notes"]
    embedder = load_embedder(arm)

    rows = []
    for i, q in enumerate(questions, 1):
        search_query = build_search_query(q.text, generator, enabled=query_rewrite == "on")
        context = retrieve_context(
            coll=coll,
            embedder=embedder,
            arm=arm,
            policy=policy,
            question=q.text,
            search_query=search_query.text,
            k=args.k,
            num_candidates=args.num_candidates,
            case=args.case,
        )
        if not context.chunks:
            print(f"[X] {q.text!r}: a busca não devolveu vizinho.", file=sys.stderr)
            return 1
        resp = generate(generator, build_messages(q.text, context.chunks, answer_language=args.lang, style=CLINICAL))
        # O juiz lê as fontes como o gerador as leu: o mesmo texto, já com a truncagem de contexto.
        sources = {ch.citation: ch.text for ch in context.chunks}
        try:
            judged = judge_answer(judge, q.text, resp.text, sources)
        except JudgeOutputError as exc:
            print(f"[X] {q.text!r}: {exc}", file=sys.stderr)
            return 1
        rows.append(
            {
                "question": q.text,
                "language": q.language,
                "group": q.group,
                "in_corpus": q.in_corpus,
                "mode": context.mode,
                "search_query": search_query.text,
                "search_query_source": search_query.source,
                "sources": list(sources),
                "answer": resp.text,
                "finish_reason": resp.finish_reason,
                "says_insufficient": judged.says_insufficient,
                "claims": [
                    {"text": c.text, "verdict": c.verdict, "support": c.support, "reason": c.reason}
                    for c in judged.claims
                ],
            }
        )
        f = judged.faithfulness
        print(
            f"[{i:2}/{len(questions)}] {context.mode:6} "
            f"{'-' if f is None else f'{f:.0%}':>4}  "
            f"{'insuficiente ' if judged.says_insufficient else ''}{q.text}"
        )

    searchable = count_searchable(coll, arm)
    out = {
        "config": {
            "arm": arm.name,
            "embedding_model": arm.model,
            "model_revision": arm.revision,
            "window": arm.window,
            "field": arm.field,
            "index": arm.index,
            "searchable": searchable,
            "policy": policy.name,
            "query_rewrite": query_rewrite,
            "case": args.case,
            "style": CLINICAL,
            "lang": args.lang,
            "k": args.k,
            "num_candidates": args.num_candidates,
            "generator": {"provider": generator.name, "model": generator.model},
            "judge": {
                "provider": judge.name,
                "model": judge.model,
                "prompt_version": JUDGE_PROMPT_VERSION,
                "prompt_sha256": judge_prompt_sha(),
            },
            "questions": str(QUESTION_SET.relative_to(ROOT)),
        },
        "score": scores_dict(rows),
        "questions": rows,
    }
    path = result_path(arm.name, policy.name, query_rewrite, datetime.now())
    ANSWER_DIR.mkdir(exist_ok=True)
    write(path, out)
    print_report(out["score"])
    print(f"[OK] Gravado em {path}")
    return 0


def rescore(path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        data["score"] = scores_dict(data["questions"])
    except ValueError as exc:
        print(f"[X] {exc}", file=sys.stderr)
        return 1
    write(path, data)
    print_report(data["score"])
    print(f"[OK] Placar atualizado em {path}")
    return 0


def calibration_sheet(path: Path, n: int) -> int:
    """Sorteia `n` afirmações do arquivo, sem o veredito do juiz, para o pesquisador julgar."""
    data = json.loads(path.read_text(encoding="utf-8"))
    claims = [
        (qi, ci) for qi, r in enumerate(data["questions"]) for ci in range(len(r["claims"]))
    ]
    if len(claims) < n:
        print(f"[X] {path.name} tem {len(claims)} afirmações; a folha pede {n}.", file=sys.stderr)
        return 1
    picked = sorted(random.Random(CALIBRATION_SEED).sample(claims, n))
    sheet = {
        "result": str(path.resolve().relative_to(ROOT)),
        "seed": CALIBRATION_SEED,
        "instructions": (
            f"Para cada afirmação, leia as fontes no acervo e preencha 'verdict' com um de "
            f"{list(CLAIM_VERDICTS)} sem consultar o arquivo de resultado."
        ),
        "claims": [
            {
                "question_index": qi,
                "claim_index": ci,
                "question": data["questions"][qi]["question"],
                "claim": data["questions"][qi]["claims"][ci]["text"],
                "sources": data["questions"][qi]["sources"],
                "verdict": None,
            }
            for qi, ci in picked
        ],
    }
    sheet_path = CALIBRATION_DIR / path.name
    if sheet_path.exists():
        print(f"[X] {sheet_path} já existe; uma folha preenchida não se sobrescreve.", file=sys.stderr)
        return 1
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    write(sheet_path, sheet)
    print(f"[OK] Folha com {n} afirmações em {sheet_path}")
    return 0


def record_agreement(sheet_path: Path) -> int:
    """Compara a folha preenchida com o juiz e grava a concordância no arquivo de resultado."""
    sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
    path = ROOT / sheet["result"]
    data = json.loads(path.read_text(encoding="utf-8"))
    pairs = []
    for entry in sheet["claims"]:
        if entry.get("verdict") not in CLAIM_VERDICTS:
            print(f"[X] {entry['claim']!r}: veredito {entry.get('verdict')!r} fora de {CLAIM_VERDICTS}", file=sys.stderr)
            return 1
        judged = data["questions"][entry["question_index"]]["claims"][entry["claim_index"]]
        if judged["text"] != entry["claim"]:
            print(f"[X] {entry['claim']!r} não é a afirmação gravada em {path.name}", file=sys.stderr)
            return 1
        # O veredito do juiz, não o revisado: o que se calibra é o juiz.
        pairs.append((judged["verdict"], entry["verdict"]))
    result = agreement(pairs)
    data["calibration"] = {
        "sheet": str(sheet_path.resolve().relative_to(ROOT)),
        "agreed": result.agreed,
        "total": result.total,
        "percent": round(result.percent, 4),
        "kappa": None if result.kappa is None else round(result.kappa, 4),
    }
    write(path, data)
    kappa = "indefinido" if result.kappa is None else f"{result.kappa:.2f}"
    print(f"concordância juiz × pesquisador: {result.agreed}/{result.total} ({result.percent:.0%}), kappa {kappa}")
    print(f"[OK] Gravada em {path}")
    return 0


def board_dict(board: Scoreboard) -> dict:
    return {
        "answers": board.answers,
        "faithfulness": None if board.faithfulness is None else round(board.faithfulness, 4),
        "citation_correct": {"correct": board.citation.correct, "total": board.citation.total},
        "insufficient_correct": {"correct": board.insufficient.correct, "total": board.insufficient.total},
    }


def scores_dict(rows: list[dict]) -> dict:
    return {
        "overall": board_dict(score(rows)),
        "by_language": {k: board_dict(v) for k, v in score_by(rows, "language").items()},
        "by_mode": {k: board_dict(v) for k, v in score_by(rows, "mode").items()},
    }


def print_report(scores: dict) -> None:
    def line(label: str, b: dict) -> str:
        f = "-" if b["faithfulness"] is None else f"{b['faithfulness']:.1%}"
        c, s = b["citation_correct"], b["insufficient_correct"]
        return (
            f"{label:8} {b['answers']:3} respostas   fidelidade {f:>6}   "
            f"citação correta {c['correct']}/{c['total']}   contexto insuficiente correto {s['correct']}/{s['total']}"
        )

    print()
    print(line("total", scores["overall"]))
    for k, b in scores["by_language"].items():
        print(line(k, b))
    for k, b in scores["by_mode"].items():
        print(line(k, b))


def write(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    if args.score:
        return rescore(Path(args.score))
    if args.calibration_sheet:
        return calibration_sheet(Path(args.calibration_sheet), args.n)
    if args.agreement:
        return record_agreement(Path(args.agreement))
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
