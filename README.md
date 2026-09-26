# TCC — Sistema RAG sobre o MIMIC-IV

Pipeline de Retrieval-Augmented Generation sobre notas de alta (discharge
summaries) de-identificadas do MIMIC-IV, com MongoDB Atlas Vector Search e
geração via Groq.

## Requisitos

- Python 3.12
- Docker (para o MongoDB Atlas Local)
- Dados do MIMIC-IV (`discharge.csv.gz`) — sob DUA do PhysioNet, não incluídos

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Crie um `.env` na raiz:

```bash
MONGO_URI=mongodb://localhost:27017/?directConnection=true
MONGO_DB=tcc_rag
MIMIC_NOTES_DIR=./dataset/mimic-iv-note/2.2/note
EMBEDDING_ARM=bge-m3@8192
GROQ_API_KEY=sua_chave_aqui
GROQ_MODEL=llama-3.1-8b-instant
```

Suba o MongoDB:

```bash
docker compose up -d
python scripts/smoke_mongo.py   # health check
```

## Pipeline

```bash
# 1. Ingestão: quebra as notas em seções e grava no Mongo
python scripts/ingest_discharge.py --limit 1000

# 2. Embeddings, por lote (ADR-0003): exporta as seções, gera os vetores na GPU
#    (scripts/codificador-no-windows.md), importa cada braço no campo próprio
python scripts/export_batch.py --out sections.jsonl
python scripts/import_batch.py vetores/bge-m3@8192 --arm bge-m3@8192

# 3. Índice de vetores do braço
python scripts/create_vector_index.py --arm bge-m3@8192 --wait

# 4. Consulta RAG ponta a ponta
HF_HUB_OFFLINE=1 python scripts/ask.py "What was the management of DKA?" -k 5
```

## Interface web

`tcc-front-end/` é uma interface estática (sem etapa de build) que consulta o
pipeline pelo servidor HTTP em `scripts/serve_api.py`.

```bash
# terminal 1 — API do RAG (carrega embedder, Mongo e LLM uma vez no startup)
HF_HUB_OFFLINE=1 python scripts/serve_api.py --port 8000

# terminal 2 — a interface
./tcc-front-end/run.sh          # http://localhost:5173
```

A API expõe `POST /query` com `{"question": ..., "history": [...]}` e devolve
`text`, `bullets`, `closing` e `sources`. O contrato completo e as opções de
`serve_api.py` (`-k`, `--lang`, `--style`, `--case`, `--collapse`, `--family-history`) estão descritos em
`tcc-front-end/README.md` e no `--help` do script.

A busca segue a política de recuperação `subject` por padrão: colapsa cópias do mesmo
texto do mesmo paciente e tira *Family History* das perguntas que não falam de família
(`docs/adr/0004-politica-de-recuperacao-subject.md`). `--collapse off --family-history
always` volta ao comportamento anterior.

## Avaliação

```bash
HF_HUB_OFFLINE=1 python scripts/evaluate_retrieval.py --out eval/results.json
```

Calcula Recall@K e MRR sobre o conjunto de teste em `eval/gold_set.json`.
