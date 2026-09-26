"""Consultas julgadas: precisão@10 e fração de Family History por braço.

Uma consulta com muitas notas certas — "paciente diabético que sofreu
amputação" tem 185 no acervo de 8k — não cabe no MRR, feito para uma nota-alvo
única. Ela é medida por precisão@10 sobre vizinhos julgados um a um, e pela
fração do top-10 que vem de Family History.

As consultas vivem em `eval/judged/queries.json` (texto, idioma, se é sobre o
paciente ou sobre a família e critério de acerto); cada uma tem o seu arquivo
de julgamentos, `eval/judged/<id>.json`, com a política de recuperação de hoje
(`baseline`). Cada outra política grava
em `eval/judged/<política>/<id>.json`, no mesmo formato.

Três passos:

    # 1. Busca o top-10 de cada braço e grava o arquivo de julgamentos com os
    #    vizinhos ainda sem veredito (preserva os vereditos de um vizinho que já
    #    estava lá). Sem --query, busca todas as consultas do conjunto. Com
    #    --texts, grava também o texto das seções, para julgar, FORA do
    #    repositório: é texto do MIMIC.
    HF_HUB_OFFLINE=1 python scripts/judged_query.py fetch --query stroke stroke_en \\
        --texts /caminho/fora/do/repo.json

    #    Com --policy, busca com outra política de recuperação. O veredito de
    #    um vizinho já julgado na mesma consulta, em qualquer política e braço,
    #    é aproveitado: só os vizinhos novos ficam sem veredito. `never` e
    #    `subject` colapsam e acrescentam a regra de Family History.
    HF_HUB_OFFLINE=1 python scripts/judged_query.py fetch --policy subject \\
        --texts /caminho/fora/do/repo.json

    # 2. Com os vereditos de uma consulta preenchidos, monta o relatório dela.
    python scripts/judged_query.py report eval/judged/stroke.json --out eval/judged/stroke.md

    # 3. Com todas julgadas, monta o relatório da armadilha do Family History,
    #    com as políticas lado a lado: baseline e toda política que tiver pasta.
    python scripts/judged_query.py trap --out eval/judged/family_history_trap.md

A busca é a mesma do A/B (exata, acervo de 8k), mas o vizinho aqui é a seção, e
não a nota: o top-10 são as 10 seções mais próximas, sem colapsar por nota. Com
o colapso por paciente, são as 10 primeiras depois de juntar as cópias do mesmo
texto do mesmo paciente. Com a regra de Family History de `never` e `subject`,
a seção sai do filtro da busca quando a regra manda.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tcc_rag.arms import get_arm  # noqa: E402
from tcc_rag.policy import (  # noqa: E402
    ALWAYS,
    AUTO,
    BASELINE,
    FAMILY_HISTORY,
    NEVER,
    POLICIES,
    RetrievalPolicy,
    get_policy,
    search_limit,
)
from tcc_rag.judged_query import (  # noqa: E402
    ARM_NAMES,
    DEFAULT_K,
    JudgedQuery,
    load_query_set,
    merge_neighbors,
    render_markdown,
    render_trap_report,
    summarize,
)

JUDGED_DIR = Path(__file__).resolve().parent.parent / "eval" / "judged"
QUERY_SET = JUDGED_DIR / "queries.json"


_FAMILY_HISTORY_RULE = {
    ALWAYS: "",
    NEVER: f", sem {FAMILY_HISTORY}",
    AUTO: f", sem {FAMILY_HISTORY} quando a pergunta não fala de família",
}


def search_description(policy: RetrievalPolicy, k: int) -> str:
    """A busca como o arquivo de julgamentos a descreve."""
    rule = _FAMILY_HISTORY_RULE[policy.family_history]
    if not policy.collapse:
        return (
            f"exata, acervo de 8k{rule}, top-{k} seções (sem colapsar por nota), "
            "a mesma consulta nos três braços"
        )
    return (
        f"exata, acervo de 8k{rule}, {search_limit(k, policy, None)} seções pedidas e colapsadas por "
        f"paciente e texto, top-{k} seções distintas, a mesma consulta nos três braços"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch", help="Busca o top-K de cada braço e grava os vizinhos a julgar.")
    fetch.add_argument("--query", nargs="+", default=None, help="Ids do conjunto; sem ele, todas.")
    fetch.add_argument("--texts", default=None, help="Grava o texto das seções aqui (fora do repositório).")
    fetch.add_argument("-k", type=int, default=DEFAULT_K)
    fetch.add_argument(
        "--policy", choices=list(POLICIES), default=BASELINE.name, help="Política de recuperação."
    )

    report = sub.add_parser("report", help="Monta o relatório a partir dos vereditos.")
    report.add_argument("judged", help="Arquivo de julgamentos com todos os vereditos.")
    report.add_argument("--out", default=None, help="Grava o relatório aqui; sem ele, imprime.")

    trap = sub.add_parser("trap", help="Monta o relatório da armadilha sobre o conjunto inteiro.")
    trap.add_argument("--out", default=None, help="Grava o relatório aqui; sem ele, imprime.")
    return p.parse_args()


def load_queries() -> list[JudgedQuery]:
    return load_query_set(json.loads(QUERY_SET.read_text(encoding="utf-8")))


def judged_path(query: JudgedQuery, policy: RetrievalPolicy = BASELINE) -> Path:
    """`<id>.json` na política de hoje; `<política>/<id>.json` nas outras."""
    folder = JUDGED_DIR if policy is BASELINE else JUDGED_DIR / policy.name
    return folder / f"{query.id}.json"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def judged_elsewhere(query: JudgedQuery) -> list[dict]:
    """Os vizinhos da consulta em todas as políticas e braços já buscados."""
    return [
        n
        for policy in POLICIES.values()
        for entry in read_json(judged_path(query, policy)).get("arms", [])
        for n in entry["neighbors"]
    ]


def fetch(args: argparse.Namespace) -> int:
    from dotenv import load_dotenv
    from pymongo import MongoClient

    from tcc_rag.cuts import FULL
    from tcc_rag.embeddings import load_embedder
    from tcc_rag.evaluation import result_config
    from tcc_rag.retrieval import search

    policy = get_policy(args.policy)
    queries = load_queries()
    if args.query:
        unknown = sorted(set(args.query) - {q.id for q in queries})
        if unknown:
            print(f"[X] Consultas fora de {QUERY_SET.name}: {', '.join(unknown)}", file=sys.stderr)
            return 1
        queries = [q for q in queries if q.id in args.query]

    load_dotenv()
    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")
    coll = MongoClient(uri, serverSelectionTimeoutMS=5_000)[db_name]["notes"]

    judged = {q.id: read_json(judged_path(q, policy)) for q in queries}
    # Um veredito dado sob a regra de Family History de um `about` não vale sob
    # a do outro: mudar o `about` de uma consulta pede julgá-la de novo.
    for q in queries:
        stored = [
            data.get("about")
            for data in (read_json(judged_path(q, p)) for p in POLICIES.values())
            if data.get("about") not in (None, q.about)
        ]
        if stored:
            print(
                f"[X] {q.id}: julgada como about {stored[0]!r}, mas {QUERY_SET.name} diz {q.about!r}; "
                "apague os arquivos de julgamentos dela antes de buscar.",
                file=sys.stderr,
            )
            return 1
    # Antes de buscar: os arquivos desta política serão reescritos.
    verdicts = {q.id: judged_elsewhere(q) for q in queries}
    arms: dict[str, list[dict]] = {q.id: [] for q in queries}
    texts: dict[str, dict[str, list[dict]]] = {q.id: {} for q in queries}

    # Braço por fora, consulta por dentro: cada modelo carrega uma vez só.
    for name in ARM_NAMES:
        arm = get_arm(name)
        embedder = load_embedder(arm)
        # Sem gold set: a relevância vem dos vereditos do arquivo.
        config = result_config(
            arm=arm, gold=None, cut=FULL, pool=args.k, num_candidates=0, k_values=[args.k], exact=True
        )
        for q in queries:
            # Mesma busca do A/B: exata, no acervo de 8k, sem filtro de seção.
            result = search(
                coll=coll, query=q.query, embedder=embedder, arm=arm, k=args.k, policy=policy, exact=True
            )
            found = [
                {"rank": rank, "note_id": ch.note_id, "section": ch.section, "score": round(ch.score, 4)}
                for rank, ch in enumerate(result.kept, start=1)
            ]
            neighbors = merge_neighbors(found, verdicts[q.id])
            kept = sum(n["verdict"] is not None for n in neighbors)
            print(
                f"[*] {q.id} / {name}: {len(neighbors)} vizinhos, {kept} com veredito preservado, "
                f"{len(result.collapsed)} colapsados, "
                f"{FAMILY_HISTORY} {'dentro' if result.family_history else 'fora'}"
            )
            entry = {
                "arm": name,
                "config": config,
                "family_history": result.family_history,
                "neighbors": neighbors,
            }
            if policy.collapse:
                # As cópias não são julgadas, mas ficam no arquivo para auditoria.
                entry["collapsed"] = [
                    {"note_id": ch.note_id, "section": ch.section, "score": round(ch.score, 4)}
                    for ch in result.collapsed
                ]
            arms[q.id].append(entry)
            texts[q.id][name] = [
                {"rank": rank, "note_id": ch.note_id, "section": ch.section, "text": ch.text}
                for rank, ch in enumerate(result.kept, start=1)
            ]
        del embedder

    for q in queries:
        data = judged[q.id]
        data["title"] = q.title
        data["query"] = q.query
        data["language"] = q.language
        data["about"] = q.about
        # Um critério já gravado fica: pode trazer nota de quem julgou.
        data.setdefault("criterion", q.criterion)
        data.setdefault("search", search_description(policy, args.k))
        data["policy"] = policy.name
        data["arms"] = arms[q.id]
        path = judged_path(q, policy)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[OK] Vizinhos gravados em {path}")
    if args.texts:
        Path(args.texts).write_text(json.dumps(texts, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[!] Texto do MIMIC em {args.texts}: apague depois de julgar.")
    return 0


def report(args: argparse.Namespace) -> int:
    judged = json.loads(Path(args.judged).read_text(encoding="utf-8"))
    try:
        summaries = summarize(judged)
    except ValueError as exc:
        print(f"[X] {exc}", file=sys.stderr)
        return 1
    return _emit(render_markdown(judged, summaries), args.out)


def trap(args: argparse.Namespace) -> int:
    queries = load_queries()
    # A política de hoje sempre; as outras, quando já têm pasta. Uma política
    # com pasta precisa de todas as consultas julgadas.
    policies = [p for p in POLICIES.values() if p is BASELINE or (JUDGED_DIR / p.name).is_dir()]
    per_policy: dict[str, dict] = {}
    for policy in policies:
        per_query = per_policy.setdefault(policy.name, {})
        for q in queries:
            path = judged_path(q, policy)
            where = path.relative_to(JUDGED_DIR)
            if not path.exists():
                print(f"[X] {q.id}: falta {where}; rode fetch --policy {policy.name} e julgue.", file=sys.stderr)
                return 1
            data = json.loads(path.read_text(encoding="utf-8"))
            # O arquivo diz se Family History pode ser acerto; tem de dizer o
            # mesmo que o conjunto.
            if data.get("about") != q.about:
                print(
                    f"[X] {where}: about {data.get('about')!r}, mas {QUERY_SET.name} diz {q.about!r}.",
                    file=sys.stderr,
                )
                return 1
            try:
                per_query[q.id] = summarize(data)
            except ValueError as exc:
                print(f"[X] {where}: {exc}", file=sys.stderr)
                return 1
    return _emit(render_trap_report(queries, per_policy), args.out)


def _emit(text: str, out: str | None) -> int:
    if out:
        Path(out).write_text(text, encoding="utf-8")
        print(f"[OK] Relatório em {out}")
    else:
        print(text, end="")
    return 0


def main() -> int:
    args = parse_args()
    return {"fetch": fetch, "report": report, "trap": trap}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
