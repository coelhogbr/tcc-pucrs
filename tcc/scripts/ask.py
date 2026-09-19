"""Pipeline RAG ponta a ponta: pergunta -> retrieve -> prompt -> LLM -> resposta.

Uso:
    python scripts/ask.py "What was the management of DKA in these patients?"
    python scripts/ask.py "..." -k 8 --section "Brief Hospital Course" --lang pt
    python scripts/ask.py "..." --trace trace.json   # salva trace estruturado

Saida no stdout: chunks recuperados, resposta do LLM com citacoes e metadados
(tokens, latencia). `--trace` grava tudo em JSON (query, contexto, resposta).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402
from pymongo import MongoClient  # noqa: E402

from tcc_rag.embeddings import load_embedder  # noqa: E402
from tcc_rag.llm import (  # noqa: E402
    DEFAULT_MAX_TOKENS,
    GenerationError,
    ProviderConfigError,
    generate,
    is_truncated,
    load_llm,
)
from tcc_rag.prompt import build_messages  # noqa: E402
from tcc_rag.retrieval import retrieve  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("query", help="Pergunta em texto livre.")
    p.add_argument("-k", type=int, default=5, help="Top-k chunks no retrieval.")
    p.add_argument("--section", default=None, help="Filtra retrieval por secao.")
    p.add_argument(
        "--embedding-model",
        default=os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
    )
    p.add_argument(
        "--llm-model",
        default=None,
        help="Sobrescreve ANTHROPIC_MODEL/GROQ_MODEL (default lido do .env).",
    )
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument(
        "--lang",
        choices=["en", "pt"],
        default="en",
        help="Idioma da resposta final (default en).",
    )
    p.add_argument("--num-candidates", type=int, default=100)
    p.add_argument("--index", default="notes_vector_index")
    p.add_argument(
        "--trace",
        default=None,
        help="Caminho pra salvar trace JSON (query + contexto + resposta).",
    )
    p.add_argument(
        "--no-llm",
        action="store_true",
        help="So mostra o retrieval, nao chama o LLM. Util pra debugar contexto.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    load_dotenv()

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")
    client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=5_000)
    coll = client[db_name]["notes"]

    print(f"[*] Embedder: {args.embedding_model}")
    embedder = load_embedder(args.embedding_model)

    print(f"[*] Query: {args.query!r}")
    print(f"[*] k={args.k}  section={args.section!r}  index={args.index}\n")

    t0 = time.perf_counter()
    chunks = retrieve(
        coll=coll,
        query=args.query,
        embedder=embedder,
        k=args.k,
        section=args.section,
        embedding_model=args.embedding_model,
        num_candidates=args.num_candidates,
        index_name=args.index,
    )
    t_retrieval = time.perf_counter() - t0

    print(f"=== Retrieval ({t_retrieval*1000:.0f} ms) — {len(chunks)} chunks ===\n")
    for i, ch in enumerate(chunks, 1):
        preview = ch.text.replace("\n", " ")[:200]
        print(f"--- #{i}  score={ch.score:.4f}  {ch.citation}  (subject={ch.subject_id})")
        print(f"    {preview}...\n")

    if args.no_llm or not chunks:
        if not chunks:
            print("[!] Nenhum chunk recuperado — pulando LLM.")
        return 0

    try:
        llm = load_llm(model=args.llm_model)
    except ProviderConfigError as exc:  # configuração, não bug: não vira traceback
        print(f"[!] {exc}")
        return 2

    print(f"=== Gerando resposta (LLM: {llm.name} / {llm.model}) ===\n")
    messages = build_messages(args.query, chunks, answer_language=args.lang)

    t0 = time.perf_counter()
    try:
        resp = generate(
            llm,
            messages,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
    except GenerationError as exc:
        print(f"[!] Falha na geracao: {exc}")
        print("    A recuperacao funcionou — os chunks acima sao o que foi encontrado.")
        return 1
    t_llm = time.perf_counter() - t0

    print(resp.text)
    print()
    if is_truncated(resp.finish_reason):
        print(f"[!] Resposta INCOMPLETA: a geracao bateu no teto de {args.max_tokens} tokens.")
        print()
    print(
        f"--- meta: model={resp.model}  finish={resp.finish_reason}  "
        f"tokens={resp.prompt_tokens}->{resp.completion_tokens} "
        f"(total={resp.total_tokens})  latency={t_llm*1000:.0f} ms"
    )

    if args.trace:
        trace = {
            "query": args.query,
            "params": {
                "k": args.k,
                "section": args.section,
                "embedding_model": args.embedding_model,
                "llm_model": resp.model,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "lang": args.lang,
            },
            "retrieval": {
                "latency_ms": round(t_retrieval * 1000, 1),
                "chunks": [
                    {
                        "rank": i,
                        "note_id": ch.note_id,
                        "subject_id": ch.subject_id,
                        "section": ch.section,
                        "section_order": ch.section_order,
                        "score": ch.score,
                        "char_count": ch.char_count,
                        "text": ch.text,
                    }
                    for i, ch in enumerate(chunks, 1)
                ],
            },
            "generation": {
                "latency_ms": round(t_llm * 1000, 1),
                "text": resp.text,
                "finish_reason": resp.finish_reason,
                "incomplete": is_truncated(resp.finish_reason),
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "total_tokens": resp.total_tokens,
            },
        }
        Path(args.trace).write_text(json.dumps(trace, indent=2, ensure_ascii=False))
        print(f"[OK] Trace salvo em {args.trace}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
