"""Nota do caso correta: a nota que o modo caso escolhe é de um paciente com a
condição perguntada?

Para cada pergunta de `eval/case_note/questions.json`, busca como a API no modo
caso (dez vizinhos, a política de recuperação pedida, ANN com o mesmo
`--num-candidates`), escolhe a nota com `choose_case_note` e julga pela regex
da condição no Discharge Diagnosis e no Chief Complaint dela
(`tcc_rag.case_note`).

    HF_HUB_OFFLINE=1 python scripts/case_note.py
    HF_HUB_OFFLINE=1 python scripts/case_note.py --arm MiniLM@256 --policy baseline

Grava `eval/case_note/<braço>_<política>_rewrite_<estado>.json`, com braço,
política e estado da reescrita na procedência, e por pergunta a nota escolhida,
a seção pela qual ganhou e o veredito. Nenhum texto do MIMIC vai ao arquivo.

Cada ❌ sobe para revisão: o pesquisador pode acrescentar à linha
`"review": {"verdict": "correct", "reason": "..."}` — a regex que erra para
menos esconde acertos — ou confirmar o erro com `"verdict": "wrong"`. Rodar de
novo preserva a revisão enquanto a nota escolhida for a mesma.

    python scripts/case_note.py --score eval/case_note/bge_m3_8192_subject_rewrite_off.json

refaz o placar de um arquivo já revisado, sem buscar.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tcc_rag.arms import add_arm_argument, resolve_arm  # noqa: E402
from tcc_rag.case_note import (  # noqa: E402
    JUDGED_SECTIONS,
    CORRECT,
    WRONG,
    Scoreboard,
    carry_reviews,
    judge,
    load_question_set,
    score,
    verdict,
)
from tcc_rag.policy import DEFAULT_POLICY, POLICIES, get_policy  # noqa: E402

CASE_NOTE_DIR = Path(__file__).resolve().parent.parent / "eval" / "case_note"
QUESTION_SET = CASE_NOTE_DIR / "questions.json"

# Os vizinhos entre os quais o modo caso escolhe a nota (`serve_api._retrieve_case`).
CASE_K = 10


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arm_argument(p)
    p.add_argument(
        "--policy", choices=list(POLICIES), default=DEFAULT_POLICY.name, help="Política de recuperação."
    )
    # Só "off" até a reescrita da consulta de busca existir (ADR-0005).
    p.add_argument("--query-rewrite", choices=["off"], default="off", help="Reescrita da consulta de busca.")
    p.add_argument("--num-candidates", type=int, default=200, help="Pool do ANN; o padrão é o da API.")
    p.add_argument("--score", default=None, help="Refaz o placar deste arquivo, sem buscar.")
    return p.parse_args()


def result_path(arm_name: str, policy_name: str, query_rewrite: str) -> Path:
    arm = re.sub(r"[^a-z0-9]+", "_", arm_name.lower()).strip("_")
    return CASE_NOTE_DIR / f"{arm}_{policy_name}_rewrite_{query_rewrite}.json"


def run(args: argparse.Namespace) -> int:
    from dotenv import load_dotenv
    from pymongo import MongoClient

    from tcc_rag.answer import choose_case_note
    from tcc_rag.embeddings import load_embedder
    from tcc_rag.retrieval import search

    load_dotenv()
    arm = resolve_arm(args.arm)
    policy = get_policy(args.policy)
    questions = load_question_set(json.loads(QUESTION_SET.read_text(encoding="utf-8")))
    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    coll = MongoClient(uri, serverSelectionTimeoutMS=5_000)[os.environ.get("MONGO_DB", "tcc_rag")]["notes"]
    embedder = load_embedder(arm)

    rows = []
    for q in questions:
        found = search(
            coll=coll,
            query=q.text,
            embedder=embedder,
            arm=arm,
            k=CASE_K,
            policy=policy,
            num_candidates=args.num_candidates,
        )
        best = choose_case_note(found.kept)
        if best is None:
            print(f"[X] {q.text!r}: a busca não devolveu vizinho.", file=sys.stderr)
            return 1
        sections: dict[str, str] = {}
        for d in coll.find({"note_id": best.note_id, "section": {"$in": list(JUDGED_SECTIONS)}}, {"section": 1, "text": 1}):
            sections[d["section"]] = f"{sections.get(d['section'], '')}\n{d['text']}"
        rows.append(
            {
                "question": q.text,
                "language": q.language,
                "condition": q.condition,
                "note_id": best.note_id,
                "section": best.section,
                "score": round(best.score, 4),
                "judge": CORRECT if judge(q, sections) else WRONG,
            }
        )

    path = result_path(arm.name, policy.name, args.query_rewrite)
    previous = json.loads(path.read_text(encoding="utf-8")).get("questions", []) if path.exists() else []
    rows = carry_reviews(rows, previous)
    board = score(rows)
    data = {
        "config": {
            "arm": arm.name,
            "embedding_model": arm.model,
            "model_revision": arm.revision,
            "window": arm.window,
            "field": arm.field,
            "index": arm.index,
            "policy": policy.name,
            "query_rewrite": args.query_rewrite,
            "k": CASE_K,
            "num_candidates": args.num_candidates,
            "choice": "choose_case_note",
            "questions": str(QUESTION_SET.relative_to(CASE_NOTE_DIR.parent.parent)),
        },
        "score": scoreboard_dict(board),
        "questions": rows,
    }
    CASE_NOTE_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_report(rows, board)
    print(f"[OK] Gravado em {path}")
    return 0


def rescore(path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        board = score(data["questions"])
    except ValueError as exc:
        print(f"[X] {exc}", file=sys.stderr)
        return 1
    data["score"] = scoreboard_dict(board)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_report(data["questions"], board)
    print(f"[OK] Placar atualizado em {path}")
    return 0


def scoreboard_dict(board: Scoreboard) -> dict:
    return {
        "correct": board.correct,
        "total": board.total,
        "pt": {"correct": board.pt.correct, "total": board.pt.total},
        "en": {"correct": board.en.correct, "total": board.en.total},
        "pending_review": board.pending,
    }


def print_report(rows: list[dict], board: Scoreboard) -> None:
    for r in rows:
        mark = "✅" if verdict(r) == CORRECT else "❌"
        reviewed = " (revisado)" if "review" in r else ""
        print(f"{mark} {r['note_id']:16} {r['section']:26} {r['question']}{reviewed}")
    print(
        f"\nnota do caso correta: {board.correct}/{board.total}   "
        f"PT {board.pt.correct}/{board.pt.total}   EN {board.en.correct}/{board.en.total}"
    )
    if board.pending:
        print(f"[!] {len(board.pending)} ❌ pedem revisão do pesquisador.")


def main() -> int:
    args = parse_args()
    if args.score:
        return rescore(Path(args.score))
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
