"""Servidor HTTP do pipeline RAG para a interface web (tcc-front-end).

Expõe `POST /query` com `{"question": ..., "history": [...]}` e devolve o JSON
que o front espera: `text` (obrigatório), `bullets`, `closing`, `sources` e
`incomplete` (a geração bateu no teto de tokens e a resposta está pela metade).
Carrega embedder + Mongo + LLM uma vez no startup e reusa a cada requisição.
Cola de HTTP e Mongo apenas: a montagem do payload vive em `tcc_rag.answer`.

Uso:
    HF_HUB_OFFLINE=1 python scripts/serve_api.py            # porta 8000
    HF_HUB_OFFLINE=1 python scripts/serve_api.py --port 8000 -k 5 --lang pt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402
from pymongo import MongoClient  # noqa: E402

from tcc_rag.answer import build_answer, choose_case_note, no_results_answer  # noqa: E402
from tcc_rag.embeddings import load_embedder  # noqa: E402
from tcc_rag.llm import generate, load_llm  # noqa: E402
from tcc_rag.prompt import build_messages  # noqa: E402
from tcc_rag.retrieval import RetrievedChunk, retrieve  # noqa: E402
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
    p.add_argument(
        "--embedding-model",
        default=os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
    )
    p.add_argument("--llm-model", default=None, help="Sobrescreve GROQ_MODEL.")
    p.add_argument("--num-candidates", type=int, default=200)
    p.add_argument("--index", default="notes_vector_index")
    return p.parse_args()


class RagHandler(BaseHTTPRequestHandler):
    # atributos de classe preenchidos em main()
    args = None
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
        except Exception as exc:  # noqa: BLE001 — devolve o erro pra UI mostrar
            self._json(500, {"text": f"Falha no pipeline RAG: {exc}"})

    def _want_case(self, question: str) -> bool:
        if self.args.case == "always":
            return True
        if self.args.case == "off":
            return False
        return bool(_CASE_RE.search(question))

    def _retrieve_case(self, question: str) -> list:
        """Acha o melhor paciente e devolve as seções narrativas só daquela nota."""
        a = self.args
        top = retrieve(
            coll=self.coll,
            query=question,
            embedder=self.embedder,
            k=10,
            embedding_model=a.embedding_model,
            num_candidates=a.num_candidates,
            index_name=a.index,
        )
        best = choose_case_note(top)
        if best is None:
            return []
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
        return chunks

    def _answer(self, question: str) -> dict:
        a = self.args
        t0 = time.perf_counter()
        mode = "case" if self._want_case(question) else "chunks"
        chunks = self._retrieve_case(question) if mode == "case" else []
        if not chunks:  # não é caso, ou o caso não achou seções -> retrieval normal
            mode = "chunks"
            chunks = retrieve(
                coll=self.coll,
                query=question,
                embedder=self.embedder,
                k=a.k,
                embedding_model=a.embedding_model,
                num_candidates=a.num_candidates,
                index_name=a.index,
            )
        if not chunks:
            return no_results_answer()
        messages = build_messages(question, chunks, answer_language=a.lang, style=a.style)
        resp = generate(self.llm, messages)  # conteudo vazio sobe como falha de geração
        elapsed = (time.perf_counter() - t0) * 1000
        note = chunks[0].note_id if mode == "case" else "-"
        print(
            f"[query/{mode}] {question[:55]!r}  {len(chunks)} chunks  note={note}  "
            f"finish={resp.finish_reason}  tokens={resp.completion_tokens}  {elapsed:.0f} ms"
        )
        return build_answer(
            resp.text, chunks, style=a.style, finish_reason=resp.finish_reason
        )

    def log_message(self, *_args) -> None:  # silencia o log padrão por request
        pass


def main() -> int:
    args = parse_args()
    load_dotenv()

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    db_name = os.environ.get("MONGO_DB", "tcc_rag")
    client: MongoClient = MongoClient(uri, serverSelectionTimeoutMS=5_000)

    print(f"[*] Embedder: {args.embedding_model}")
    RagHandler.embedder = load_embedder(args.embedding_model)
    RagHandler.coll = client[db_name]["notes"]
    RagHandler.llm = load_llm(model=args.llm_model)
    RagHandler.args = args

    server = ThreadingHTTPServer((args.host, args.port), RagHandler)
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
