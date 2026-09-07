"""Servidor HTTP do pipeline RAG para a interface web (tcc-front-end).

Expõe `POST /query` com `{"question": ..., "history": [...]}` e devolve o JSON
que o front espera: `text` (obrigatório), `bullets`, `closing`, `sources`.
Carrega embedder + Mongo + LLM uma vez no startup e reusa a cada requisição.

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

from tcc_rag.embeddings import load_embedder  # noqa: E402
from tcc_rag.llm import load_llm  # noqa: E402
from tcc_rag.prompt import build_messages  # noqa: E402
from tcc_rag.retrieval import RetrievedChunk, retrieve  # noqa: E402

# Seções narrativas de uma nota, em ordem de leitura (usadas no modo "caso").
CASE_SECTIONS = (
    "Chief Complaint",
    "History of Present Illness",
    "Brief Hospital Course",
    "Pertinent Results",
    "Discharge Diagnosis",
)
MAX_SEC_CHARS = 2000  # corta seções longas (ex: Brief Hospital Course) no contexto

# Seções que caracterizam o caso ATUAL (evita escolher a nota por Family/Past History).
PRIMARY_SECTIONS = (
    "Discharge Diagnosis",
    "History of Present Illness",
    "Brief Hospital Course",
    "Chief Complaint",
)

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
        choices=["plain", "clinical"],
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


_CITE_INLINE = re.compile(r"\s*\[[^\]]*\d{3,}-[A-Za-z]{1,4}-\d+[^\]]*\]")


def clean_md(s: str) -> str:
    s = _CITE_INLINE.sub("", s)              # tira citações [note_id#section] inline
    s = re.sub(r"^#{1,6}\s*", "", s)          # tira marcador de título markdown
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    return s.replace("`", "").strip()


_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_NOTE_ID = re.compile(r"\d{3,}-[A-Za-z]{1,4}-\d+")


def _is_citation_line(line: str) -> bool:
    """Linha que é tag de citação / cabeçalho de fontes (o painel já mostra isso)."""
    s = line.strip().lower()
    return bool(_NOTE_ID.search(s)) or s.startswith(
        ("fonte", "source", "referê", "refere", "---", "===", "citaç", "citac")
    )


def split_answer(text: str) -> dict:
    """Separa a resposta do LLM em abertura + bullets (markdown) + encerramento.

    Faz o texto render bem na UI; se não houver bullets, tudo vai em `text`.
    Descarta linhas de citação/fontes (mostradas à parte no painel de fontes).
    """
    opening: list[str] = []
    bullets: list[dict] = []
    closing: list[str] = []
    stage = "open"
    for line in text.strip().splitlines():
        if _is_citation_line(line):
            continue
        m = _BULLET.match(line)
        if m:
            stage = "bullets"
            item = clean_md(m.group(1))
            head, sep, rest = item.partition(": ")
            if sep and len(head) <= 40:
                bullets.append({"label": head, "text": rest.strip()})
            else:
                bullets.append({"label": "", "text": item})
        elif line.strip():
            (opening if stage == "open" else closing).append(clean_md(line))
            if stage == "bullets":
                stage = "closing"
    text_out = " ".join(opening)
    if not text_out and not bullets:  # resposta sem estrutura -> tudo em text
        text_out = clean_md(text.strip())
    return {
        "text": text_out,
        "bullets": bullets,
        "closing": " ".join(closing),
    }


def chunk_to_source(ch) -> dict:
    return {
        "title": f"{ch.section} — {ch.note_id}",
        "meta": f"MIMIC-IV discharge • {ch.section} • score {ch.score:.3f}",
        "url": "#",
        "snippet": ch.text.strip().replace("\n", " ")[:240],
    }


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
        if not top:
            return []
        best = next((c for c in top if c.section in PRIMARY_SECTIONS), top[0])
        # Prefere ancorar no Discharge Diagnosis (o "veredito" da internação) quando
        # ele estiver a menos de 0.03 do melhor score — evita nota onde o termo é
        # só menção de passagem (ex: "diabetes" no histórico).
        dx = next(
            (c for c in top if c.section == "Discharge Diagnosis" and c.score >= best.score - 0.03),
            None,
        )
        best = dx or best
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
            return {
                "text": "Nenhum trecho relevante foi recuperado no índice para essa consulta.",
                "bullets": [],
                "sources": [],
            }
        messages = build_messages(question, chunks, answer_language=a.lang, style=a.style)
        resp = self.llm.complete(messages=messages)
        elapsed = (time.perf_counter() - t0) * 1000
        note = chunks[0].note_id if mode == "case" else "-"
        print(f"[query/{mode}] {question[:55]!r}  {len(chunks)} chunks  note={note}  {elapsed:.0f} ms")
        out = split_answer(resp.text)
        out["sources"] = [chunk_to_source(ch) for ch in chunks]
        return out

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
