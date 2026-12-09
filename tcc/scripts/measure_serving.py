"""Mede se o notebook aguenta servir um braço: memória e latência por pergunta.

A troca do braço padrão da interface depende desta medição (ticket 09 da spec
do bge-m3): um notebook de 7 GB que ainda roda o Mongo não pode entrar em swap.
Com o Mongo de pé, o script:

1. aquece o índice de cada braço com uma busca exata, que lê todos os vetores,
   e mede a memória do mongot com os índices carregados e o tamanho em disco
   de cada índice;
2. carrega o embedder do braço como a API carrega (`load_embedder`) e mede a
   memória residente do processo antes e depois;
3. embeda uma a uma as perguntas dos gold sets (inglês e as duas versões em
   português) e mede a latência do embedding e a do `$vectorSearch` que a API
   faria em seguida (ANN, mesmo k e mesmo pool da API);
4. extrapola o índice do braço para o acervo completo, com a conta à vista.

A primeira pergunta paga o aquecimento do torch e sai da série: é reportada à
parte. Tudo vai para um JSON, para o volume citar os números com a procedência.

Uso:
    HF_HUB_OFFLINE=1 python scripts/measure_serving.py
    HF_HUB_OFFLINE=1 python scripts/measure_serving.py --arm MiniLM@256 --out /tmp/minilm.json

Sem `--out`, grava em eval/serving/<campo do braço>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from dotenv import load_dotenv  # noqa: E402
from pymongo import MongoClient  # noqa: E402
from pymongo.collection import Collection  # noqa: E402

from tcc_rag.arms import ARMS, ARM_NAMES, BGE_M3_8192, Arm, get_arm  # noqa: E402
from tcc_rag.capacity import extrapolate, latency_summary  # noqa: E402
from tcc_rag.embeddings import load_embedder  # noqa: E402
from tcc_rag.retrieval import vector_search_stage  # noqa: E402

# Notas do discharge do MIMIC-IV inteiro: o acervo completo da spec.
FULL_CORPUS_NOTES = 331_794
GOLD_SETS = (
    "eval/gold_set.json",
    "eval/gold_set_pt_technical.json",
    "eval/gold_set_pt_colloquial.json",
)
MIB = 1024 * 1024


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arm", choices=ARM_NAMES, default=BGE_M3_8192.name, help="Braço a medir.")
    p.add_argument("--gold", nargs="+", default=list(GOLD_SETS), help="Gold sets de onde vêm as perguntas.")
    # Os mesmos da API (serve_api.py): o que se mede é o que a interface faria.
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--num-candidates", type=int, default=200)
    p.add_argument("--container", default="tcc-mongo-atlas-local")
    p.add_argument("--out", default=None, help="JSON com as medidas (default: eval/serving/<campo do braço>.json).")
    return p.parse_args()


def proc_status() -> dict[str, int]:
    """VmRSS, VmHWM (pico) e a divisão do RSS em anônima e de arquivo, em bytes.

    Os pesos do modelo vêm mapeados do arquivo do cache: essa parte do RSS o
    kernel devolve sob pressão sem ir ao swap; a anônima, não.
    """
    out = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in ("VmRSS", "VmHWM", "RssAnon", "RssFile"):
            out[key] = int(rest.split()[0]) * 1024
    return out


def meminfo() -> dict[str, int]:
    """Memória e swap da máquina, em bytes."""
    keys = ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree")
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in keys:
            out[key] = int(rest.split()[0]) * 1024
    return out


def swap_pages() -> dict[str, int]:
    """Páginas trocadas com o swap desde o boot: o delta diz se a medição paginou."""
    out = {}
    for line in Path("/proc/vmstat").read_text().splitlines():
        key, _, value = line.partition(" ")
        if key in ("pswpin", "pswpout"):
            out[key] = int(value)
    return out


def docker_sh(container: str, script: str) -> str:
    return subprocess.run(
        ["docker", "exec", container, "sh", "-c", script],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def mongot_memory(container: str) -> dict[str, int]:
    """RSS do mongot (anônima, de arquivo e pico) e o uso do container, em bytes."""
    # Pelo executável, não pela linha de comando: a do próprio `sh` que procura
    # também contém "MongotCli".
    script = (
        'for d in /proc/[0-9]*; do '
        'case "$(readlink "$d/exe")" in /opt/mongot/*/java) '
        'grep -E "^(VmRSS|VmHWM|RssAnon|RssFile):" "$d/status";; esac; done'
    )
    out = {}
    for line in docker_sh(container, script).splitlines():
        key, _, rest = line.partition(":")
        out[key] = int(rest.split()[0]) * 1024
    if not out:
        raise RuntimeError(f"Não achei o processo do mongot no container {container!r}.")
    cgroup = docker_sh(
        container,
        "cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes",
    )
    out["container_memory"] = int(cgroup.strip())
    return out


def index_disk_bytes(container: str, coll: Collection) -> dict[str, int]:
    """Tamanho em disco, no mongot, do índice de cada braço."""
    ids = {i["name"]: i["id"] for i in coll.list_search_indexes()}
    sizes = {}
    for arm in ARMS:
        if arm.index not in ids:
            continue
        # Sem pipe: um `du` que falha derruba a medição, em vez de virar 0 byte.
        out = docker_sh(container, f"du -sb /data/mongot/{ids[arm.index]}_*")
        sizes[arm.name] = sum(int(line.split()[0]) for line in out.splitlines())
        if not sizes[arm.name]:
            raise RuntimeError(f"O índice {arm.index!r} não tem arquivo no mongot.")
    return sizes


def warm_index(coll: Collection, arm: Arm) -> float:
    """Busca exata com um vetor qualquer: lê todos os vetores do índice."""
    rng = random.Random(0)
    vec = [rng.gauss(0, 1) for _ in range(arm.dim)]
    t0 = time.perf_counter()
    list(coll.aggregate([vector_search_stage(arm, vec, k=1, num_candidates=1, exact=True)]))
    return time.perf_counter() - t0


def mib(n: float) -> float:
    return round(n / MIB, 1)


def main() -> int:
    args = parse_args()
    load_dotenv()
    arm = get_arm(args.arm)
    out_path = Path(args.out or f"eval/serving/{arm.field}.json")

    uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017/?directConnection=true")
    coll = MongoClient(uri, serverSelectionTimeoutMS=5_000)[os.environ.get("MONGO_DB", "tcc_rag")]["notes"]

    questions = []
    for g in args.gold:
        for q in json.loads(Path(g).read_text(encoding="utf-8"))["queries"]:
            questions.append({"gold": g, "id": q["id"], "query": q["query"]})
    if not questions:
        print("[X] Os gold sets não trazem pergunta nenhuma.")
        return 2

    system_before = meminfo()
    swap_before = swap_pages()
    print(f"[*] Máquina: {mib(system_before['MemTotal'])} MiB, {mib(system_before['MemAvailable'])} MiB disponíveis")

    # 1. índices aquecidos
    searchable = {i["name"] for i in coll.list_search_indexes() if i.get("queryable")}
    warmed = {}
    for a in ARMS:
        if a.index in searchable:
            warmed[a.name] = round(warm_index(coll, a), 2)
            print(f"[*] Índice {a.index} aquecido em {warmed[a.name]} s")
    mongot = mongot_memory(args.container)
    disk = index_disk_bytes(args.container, coll)
    print(f"[*] mongot: RSS {mib(mongot['VmRSS'])} MiB (arquivo {mib(mongot['RssFile'])} MiB), "
          f"container {mib(mongot['container_memory'])} MiB")

    # 2. a API: embedder carregado
    rss_before = proc_status()
    t0 = time.perf_counter()
    embedder = load_embedder(arm)
    load_s = time.perf_counter() - t0
    rss_loaded = proc_status()
    print(f"[*] Embedder {arm.name} em {embedder.device}: carregado em {load_s:.1f} s, "
          f"RSS {mib(rss_before['VmRSS'])} -> {mib(rss_loaded['VmRSS'])} MiB")

    # 3. latência por pergunta
    t0 = time.perf_counter()
    embedder.encode([questions[0]["query"]])
    first_ms = (time.perf_counter() - t0) * 1000

    per_question = []
    for q in questions:
        t0 = time.perf_counter()
        vec = embedder.encode([q["query"]])[0].tolist()
        t1 = time.perf_counter()
        stage = vector_search_stage(arm, vec, k=args.k, num_candidates=args.num_candidates)
        list(coll.aggregate([stage, {"$project": {"_id": 1}}]))
        t2 = time.perf_counter()
        per_question.append({**q, "embed_ms": round((t1 - t0) * 1000, 1), "search_ms": round((t2 - t1) * 1000, 1)})

    embed = {k: round(v, 1) for k, v in latency_summary([q["embed_ms"] for q in per_question]).items()}
    search = {k: round(v, 1) for k, v in latency_summary([q["search_ms"] for q in per_question]).items()}
    rss_after = proc_status()
    system_after = meminfo()
    swap_after = swap_pages()
    swapped = {k: swap_after[k] - v for k, v in swap_before.items()}
    print(f"[*] Embedding: mediana {embed['median_ms']:.0f} ms, pior {embed['max_ms']:.0f} ms "
          f"({embed['n']} perguntas; a primeira, fora da série, {first_ms:.0f} ms)")
    print(f"[*] $vectorSearch: mediana {search['median_ms']:.0f} ms, pior {search['max_ms']:.0f} ms")
    print(f"[*] API: RSS {mib(rss_after['VmRSS'])} MiB (anônima {mib(rss_after['RssAnon'])}, "
          f"arquivo {mib(rss_after['RssFile'])}), pico {mib(rss_after['VmHWM'])} MiB")
    print(f"[*] Swap durante a medição: {swapped['pswpin']} páginas lidas, {swapped['pswpout']} escritas; "
          f"disponível {mib(system_before['MemAvailable'])} -> {mib(system_after['MemAvailable'])} MiB")

    # 4. extrapolação para o acervo completo
    # A base são as notas do acervo, com ou sem seção embedável: é a mesma
    # contagem que as 331 794 do acervo completo.
    sections = coll.count_documents({arm.field: {"$exists": True}})
    notes = len(coll.distinct("note_id"))
    extrapolations = {}
    if arm.name in disk:
        extrapolations["index_disk"] = extrapolate(
            mib(disk[arm.name]), measured_notes=notes, target_notes=FULL_CORPUS_NOTES, unit="MiB"
        )
    extrapolations["sections"] = extrapolate(sections, measured_notes=notes, target_notes=FULL_CORPUS_NOTES)
    raw = mib(sections * arm.dim * 4)
    extrapolations["raw_vectors"] = extrapolate(raw, measured_notes=notes, target_notes=FULL_CORPUS_NOTES, unit="MiB")
    for name, e in extrapolations.items():
        print(f"[*] Acervo completo, {name}: {e.formula()}")

    result = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "arm": arm.name,
        "model": arm.model,
        "model_revision": arm.revision,
        "window": arm.window,
        "device": embedder.device,
        "host": {"cpu_count": os.cpu_count(), "python": platform.python_version()},
        "corpus": {"notes": notes, "sections": sections},
        "search": {"k": args.k, "num_candidates": args.num_candidates, "exact": False},
        "system_mib": {
            "before": {k: mib(v) for k, v in system_before.items()},
            "after": {k: mib(v) for k, v in system_after.items()},
        },
        "swap_pages_during_measurement": swapped,
        "api_mib": {
            "rss_before_embedder": mib(rss_before["VmRSS"]),
            "rss_embedder_loaded": mib(rss_loaded["VmRSS"]),
            "rss_after_questions": mib(rss_after["VmRSS"]),
            "peak": mib(rss_after["VmHWM"]),
            "anon_after_questions": mib(rss_after["RssAnon"]),
            "file_after_questions": mib(rss_after["RssFile"]),
        },
        "embedder_load_s": round(load_s, 1),
        "mongot_mib": {k: mib(v) for k, v in mongot.items()},
        "index_warmup_s": warmed,
        "index_disk_mib": {k: mib(v) for k, v in disk.items()},
        "latency": {"first_question_ms": round(first_ms, 1), "embed": embed, "search": search},
        "full_corpus": {
            "target_notes": FULL_CORPUS_NOTES,
            **{name: {"value": round(e.value, 1), "formula": e.formula()} for name, e in extrapolations.items()},
        },
        "per_question": per_question,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
