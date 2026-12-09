"""Servidor HTTP do pipeline RAG para a interface web (tcc-front-end).

Expõe `POST /query` com `{"question": ..., "history": [...]}` e devolve o JSON
que o front espera: `text` (obrigatório), `bullets`, `closing`, `sources`,
`incomplete` (a geração bateu no teto de tokens e a resposta está pela metade)
e `neighbors` (todos os candidatos que o `$vectorSearch` devolveu, marcados
como usados no contexto ou descartados, para o painel de auditoria).
A busca segue uma política de recuperação (`tcc_rag.policy`), por padrão a
`subject`: com `--collapse on`, cópias do mesmo texto do mesmo paciente contam
uma vez e sobem ao painel como descartadas; com `--family-history auto`, a
pergunta que não fala de família busca sem Family History (`always` e `never`
forçam). `--collapse off --family-history always` volta ao comportamento de
antes das regras (`baseline`). O log de cada pergunta mostra a política e se
Family History entrou na busca.
Antes de buscar, a pergunta é reescrita pelo LLM como frase clínica curta em
inglês — a consulta de busca, que vai ao embedder nas duas buscas (ADR-0005).
A pergunta continua indo ao prompt e à regra de Family History. Se a reescrita
falhar, a consulta de busca é a pergunta sem o enquadramento. `--query-rewrite
off` (ou `QUERY_REWRITE=off` no `.env`) desliga; o log mostra a consulta de
busca, de onde ela veio e quanto a reescrita levou.
Quando uma etapa falha, o corpo da resposta de erro carrega `stage` — qual
etapa falhou — e as `sources` que a recuperação já tinha encontrado.
Carrega embedder + Mongo + LLM uma vez no startup e reusa a cada requisição.
Cola de HTTP e Mongo apenas: a montagem do payload vive em `tcc_rag.answer`.

Uso:
    HF_HUB_OFFLINE=1 python scripts/serve_api.py            # porta 8000
    HF_HUB_OFFLINE=1 python scripts/serve_api.py --port 8000 -k 5 --lang pt
    HF_HUB_OFFLINE=1 python scripts/serve_api.py --arm MiniLM@256   # ou EMBEDDING_ARM no .env
    HF_HUB_OFFLINE=1 python scripts/serve_api.py --collapse off --family-history always   # baseline
    HF_HUB_OFFLINE=1 python scripts/serve_api.py --family-history never   # Family History sempre fora
    HF_HUB_OFFLINE=1 python scripts/serve_api.py --query-rewrite off   # embeda a própria pergunta
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402
from pymongo import MongoClient  # noqa: E402

from tcc_rag.answer import (  # noqa: E402
    GENERATION,
    RETRIEVAL,
    build_answer,
    choose_case_note,
    failure_answer,
    no_results_answer,
)
from tcc_rag.arms import add_arm_argument, resolve_arm  # noqa: E402
from tcc_rag.embeddings import load_embedder  # noqa: E402
from tcc_rag.llm import ProviderConfigError, generate, load_llm  # noqa: E402
from tcc_rag.policy import (  # noqa: E402
    add_policy_arguments,
    policy_from_args,
    searches_family_history,
)
from tcc_rag.prompt import build_messages  # noqa: E402
from tcc_rag.retrieval import RetrievedChunk, retrieve, search  # noqa: E402
from tcc_rag.search_query import (  # noqa: E402
    add_query_rewrite_argument,
    build_search_query,
    resolve_query_rewrite,
)
from tcc_rag.style import STYLES  # noqa: E402

# Seções narrativas de uma nota, em ordem de leitura (usadas no modo "caso").
CASE_SECTIONS = (
    "Chief Complaint",
    "History of Present Illness",
    "Brief Hospital Course",
    "Pertinent Results",
    "Discharge Diagnosis",
)
MAX_SEC_CHARS = 2000  # corta seções longas (ex: Brief Hospital Course) no contexto

# Perguntas do tipo "me fale sobre um paciente / caso" -> modo caso.
_CASE_RE = re.compile(r"\b(patient|paciente|case|caso)\b|tell me about|fale sobre|descrev|resum|hist[óo]ria", re.I)

# Código HTTP por etapa que falhou: geração é falha do provider, que está do
# outro lado de uma chamada — 502; o resto é problema daqui.
STAGE_STATUS = {GENERATION: 502, RETRIEVAL: 500}


class PipelineFailure(Exception):
    """Uma etapa do pipeline falhou, com o que as etapas anteriores produziram."""

    def __init__(
        self,
        stage: str,
        message: str,
        chunks: Sequence[RetrievedChunk] = (),
        candidates: Sequence[RetrievedChunk] = (),
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.chunks = list(chunks)
        self.candidates = list(candidates)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("-k", type=int, default=8, help="Top-k chunks no retrieval.")
    p.add_argument("--lang", choices=["pt", "en"], default="pt", help="Idioma da resposta.")
    p.add_argument(
        "--style",
        choices=list(STYLES),
        default="plain",
        help="'plain' = linguagem leiga sem jargao; 'clinical' = tecnico com citacoes.",
    )
    p.add_argument(
        "--case",
        choices=["auto", "always", "off"],
        default="auto",
        help="Modo caso (narra 1 paciente): 'auto' detecta pela pergunta; 'always'/'off' forçam.",
    )
    add_policy_arguments(p)
    add_query_rewrite_argument(p)
    add_arm_argument(p)
    p.add_argument("--llm-model", default=None, help="Sobrescreve ANTHROPIC_MODEL/GROQ_MODEL.")
    p.add_argument("--num-candidates", type=int, default=200)
    return p.parse_args()


class RagHandler(BaseHTTPRequestHandler):
    # atributos de classe preenchidos em main()
    args = None
    arm = None
    policy = None
    query_rewrite = None
    coll = None
    embedder = None
    llm = None

    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/health":
            self._json(200, {"status": "ok"})
        else:
            self._json(404, {"text": "Rota não encontrada. Use POST /query."})

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/query":
            self._json(404, {"text": "Rota não encontrada. Use POST /query."})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            question = (payload.get("question") or "").strip()
        except (ValueError, json.JSONDecodeError):
            self._json(400, {"text": "Corpo inválido: envie JSON com 'question'."})
            return
        if not question:
            self._json(400, {"text": "Pergunta vazia."})
            return

        try:
            answer = self._answer(question)
            self._json(200, answer)
        except PipelineFailure as exc:
            # A UI precisa saber qual etapa falhou e ver as fontes que sobraram.
            self._json(
                STAGE_STATUS.get(exc.stage, 500),
                failure_answer(exc.stage, exc.message, exc.chunks, exc.candidates),
            )
        except Exception as exc:  # noqa: BLE001 — devolve o erro pra UI mostrar
            self._json(500, failure_answer(None, f"Falha no pipeline RAG: {exc}", []))

    def _want_case(self, question: str) -> bool:
        if self.args.case == "always":
            return True
        if self.args.case == "off":
            return False
        return bool(_CASE_RE.search(question))

    def _retrieve_case(
        self, question: str, search_query: str
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Acha o melhor paciente e devolve as seções narrativas só daquela nota.

        Devolve também os vizinhos — os dez vizinhos que a busca vetorial
        considerou antes da escolha, mais as cópias que o colapso tirou deles.
        Eles não vão ao prompt, mas sobem ao painel: sem os descartados a
        escolha da nota é invisível.
        """
        a = self.args
        found = search(
            coll=self.coll,
            query=search_query,
            embedder=self.embedder,
            arm=self.arm,
            k=10,
            policy=self.policy,
            num_candidates=a.num_candidates,
            question=question,
        )
        # A nota sai dos mantidos: uma cópia não pode ganhar a escolha pelo mesmo texto.
        best = choose_case_note(found.kept)
        if best is None:
            return [], found.neighbors
        note_id, score = best.note_id, best.score
        docs = list(
            self.coll.find(
                {"note_id": note_id, "section": {"$in": list(CASE_SECTIONS)}},
                projection={"_id": 0, "note_id": 1, "subject_id": 1, "section": 1,
                            "section_order": 1, "text": 1},
            ).sort("section_order", 1)
        )
        chunks = []
        for d in docs:
            text = d["text"].strip()[:MAX_SEC_CHARS]
            chunks.append(
                RetrievedChunk(
                    note_id=d["note_id"],
                    subject_id=d.get("subject_id", ""),
                    section=d["section"],
                    section_order=d["section_order"],
                    text=text,
                    char_count=len(text),
                    score=score,
                )
            )
        return chunks, found.neighbors

    def _answer(self, question: str) -> dict:
        a = self.args
        t0 = time.perf_counter()
        mode = "case" if self._want_case(question) else "chunks"
        try:
            # A falha da reescrita já volta como recuo: daqui só sai a consulta de busca.
            t_rewrite = time.perf_counter()
            search_query = build_search_query(
                question, self.llm, enabled=self.query_rewrite == "on"
            )
            rewrite_ms = (time.perf_counter() - t_rewrite) * 1000
            chunks, candidates = (
                self._retrieve_case(question, search_query.text) if mode == "case" else ([], [])
            )
            if not chunks:  # não é caso, ou o caso não achou seções -> retrieval normal
                mode = "chunks"
                found = search(
                    coll=self.coll,
                    query=search_query.text,
                    embedder=self.embedder,
                    arm=self.arm,
                    k=a.k,
                    policy=self.policy,
                    num_candidates=a.num_candidates,
                    question=question,
                )
                # Fora do modo caso não há escolha de nota: todo vizinho mantido
                # entra no contexto, e só as cópias colapsadas sobem descartadas.
                # Os vizinhos do modo caso, se houve tentativa, ficam para trás
                # de propósito: o painel audita a busca que produziu o contexto,
                # e misturar duas buscas numa lista só daria um ranking que nunca
                # existiu.
                chunks, candidates = found.kept, found.neighbors
        except Exception as exc:  # noqa: BLE001 — Mongo fora, índice ausente, embedder
            raise PipelineFailure(RETRIEVAL, str(exc)) from exc
        if not chunks:
            return no_results_answer()
        messages = build_messages(question, chunks, answer_language=a.lang, style=a.style)
        try:
            # Conteúdo vazio e limite de taxa insistente sobem como falha de geração;
            # as seções recuperadas vão junto, porque a recuperação funcionou.
            resp = generate(self.llm, messages)
        except Exception as exc:  # noqa: BLE001
            raise PipelineFailure(GENERATION, str(exc), chunks, candidates) from exc
        elapsed = (time.perf_counter() - t0) * 1000
        note = chunks[0].note_id if mode == "case" else "-"
        # A regra depende só da política e da pergunta: vale para as duas buscas.
        family_history = "in" if searches_family_history(self.policy, question) else "out"
        print(
            f"[query/{mode}] {question[:55]!r}  policy={self.policy.name}  "
            f"family_history={family_history}  "
            f"search_query={search_query.text[:55]!r} ({search_query.source}, {rewrite_ms:.0f} ms)  "
            f"{len(chunks)} chunks  "
            f"{len(candidates)} vizinhos  note={note}  "
            f"finish={resp.finish_reason}  tokens={resp.completion_tokens}  {elapsed:.0f} ms"
        )
        return build_answer(
            resp.text,
            chunks,
            style=a.style,
            finish_reason=resp.finish_reason,
            candidates=candidates,
        )

    def log_message(self, *_args) -> None:  # silencia o log padrão por request
        pass


def main() -> int:
    args = parse_args()
    load_dotenv()
    arm = resolve_arm(args.arm)
    try:
        query_rewrite = resolve_query_rewrite(args.query_rewrite)
    except ValueError as exc:  # configuração, não bug: não vira traceback
        print(f"[!] {exc}")
        return 2

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")
    client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=5_000)

    try:
        llm = load_llm(model=args.llm_model)
    except ProviderConfigError as exc:  # configuração, não bug: não vira traceback
        print(f"[!] {exc}")
        return 2

    RagHandler.embedder = load_embedder(arm)
    print(
        f"[*] Embedder: braco {arm.name} ({arm.model}@{arm.window}, "
        f"campo {arm.field}, indice {arm.index}, {RagHandler.embedder.device})"
    )
    RagHandler.arm = arm
    RagHandler.policy = policy_from_args(args)
    RagHandler.query_rewrite = query_rewrite
    RagHandler.coll = client[db_name]["notes"]
    RagHandler.llm = llm
    RagHandler.args = args

    # Aquecimento antes de abrir a porta: com o bge-m3 em CPU e o notebook sob
    # pressão de memória, a primeira busca relê pesos e índice do disco e já
    # levou mais de um minuto (ticket 09). O run.sh espera o /health, então
    # quem paga é a subida, não a primeira pergunta.
    t0 = time.perf_counter()
    try:
        retrieve(coll=RagHandler.coll, query="warm-up", embedder=RagHandler.embedder, arm=arm,
                 k=1, num_candidates=args.num_candidates)
        print(f"[*] Aquecimento: embedder e indice {arm.index} em {time.perf_counter() - t0:.1f} s")
    except Exception as exc:  # noqa: BLE001 — a falha real aparece na primeira pergunta
        print(f"[!] Aquecimento falhou ({exc}); a primeira pergunta paga o carregamento.")

    server = ThreadingHTTPServer((args.host, args.port), RagHandler)
    print(f"[*] LLM: {llm.name} / {llm.model}")
    print(
        f"[*] Política de recuperação: {RagHandler.policy.name} (colapso {args.collapse}, "
        f"Family History {args.family_history})"
    )
    print(f"[*] Reescrita da consulta de busca: {query_rewrite} ({llm.name} / {llm.model})")
    print(f"[OK] RAG API em http://{args.host}:{args.port}/query  (k={args.k}, lang={args.lang})")
    print("     Ctrl+C para parar.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Encerrando.")
        server.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
