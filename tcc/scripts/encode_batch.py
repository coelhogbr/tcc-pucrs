# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "numpy",
#     "torch==2.9.1",
#     "transformers==4.57.6",
#     "sentence-transformers==3.3.1",
#     "tqdm",
# ]
#
# # A RTX 5070 é Blackwell (sm_120): precisa de um torch compilado para CUDA
# # 12.8 ou mais novo. No Windows, o PyPI só tem o torch de CPU; o índice do
# # PyTorch tem o build cu128.
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32'" }]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
"""Codificador do lote: embeda as seções de um `.jsonl` exportado e devolve,
por braço, os vetores, a lista ordenada de identificadores e um manifesto.

Roda no desktop, que não tem o repositório, o Mongo nem o dataset (ADR-0003):
é um arquivo só, com as dependências declaradas acima para o `uv run`, e não
importa nada do pacote do projeto. O mesmo arquivo é importável no notebook,
e é assim que os testes percorrem o ciclo com um modelo falso injetado.
Passo a passo para o Windows: `codificador-no-windows.md`, ao lado deste arquivo.

Uso:
    uv run encode_batch.py sections.jsonl --benchmark
    uv run encode_batch.py sections.jsonl --out vetores [--arms bge-m3@8192 ...] [--cpu]

Sem CUDA visível, recusa começar: embedar em CPU tem de ser pedido com `--cpu`.

Cada braço embeda as seções da mais longa para a mais curta, em lotes da GPU
montados por orçamento de tokens (o lote paga o preenchimento até a seção mais
longa dele). Num erro de falta de memória, o lote é refeito com metade do
preenchimento, e o orçamento menor vale até o fim; o que já foi embedado fica. O progresso vai para
`<out>/<braço>/checkpoint/`: rodar o mesmo comando de novo retoma de onde
parou, e um braço já terminado sobre a mesma entrada não é refeito.

Saída, em `<out>/<braço>/`:
    vectors.npy    float32, (seções, dimensão), normalizados em L2
    ids.json       identificadores, na ordem das linhas de `vectors.npy`
    manifest.json  braço, modelo, revisão, janela, dimensão, versões, dispositivo,
                   GPU, seções, impressão digital da entrada e horários

Nenhum dos três leva texto clínico; os checkpoints também não.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ArmSpec:
    """Espelho de `tcc_rag.arms.Arm`, que este arquivo não pode importar.
    `tests/test_batch.py` confere que os dois não divergem."""

    name: str
    model: str
    revision: str
    window: int
    dim: int


_BGE_M3 = "BAAI/bge-m3"
_BGE_M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"

ARMS: dict[str, ArmSpec] = {
    a.name: a
    for a in (
        ArmSpec(
            name="MiniLM@256",
            model="sentence-transformers/all-MiniLM-L6-v2",
            revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
            window=256,
            dim=384,
        ),
        # Mesma janela do MiniLM: isola o efeito do modelo.
        ArmSpec(name="bge-m3@256", model=_BGE_M3, revision=_BGE_M3_REVISION, window=256, dim=1024),
        # Janela nativa, a seção inteira: isola o efeito da janela.
        ArmSpec(name="bge-m3@8192", model=_BGE_M3, revision=_BGE_M3_REVISION, window=8192, dim=1024),
    )
}

# Tokens por lote da GPU, contando o preenchimento. Cabe folgado nos 12 GB da
# RTX 5070; se não couber, o recuo por falta de memória acha o valor.
DEFAULT_TOKEN_BUDGET = 16384
# Seções embedadas entre dois checkpoints.
DEFAULT_CHECKPOINT_EVERY = 2000
BENCHMARK_SECTIONS = 200

_LIBRARIES = ("numpy", "torch", "transformers", "sentence-transformers")


def _silent(_message: str) -> None:
    pass


def pick_device(cpu: bool, cuda_available: bool) -> str:
    """CUDA, ou CPU só se pedida: horas de CPU por engano custam a noite."""
    if cpu:
        return "cpu"
    if not cuda_available:
        raise SystemExit(
            "O torch não enxerga CUDA: sem GPU, este codificador levaria horas por braço.\n"
            "Confira o driver da NVIDIA (nvidia-smi) e se o torch é build CUDA: na linha "
            "'[*] torch' acima, 'CUDA None' quer dizer torch de CPU.\n"
            "Para embedar em CPU de propósito, passe --cpu."
        )
    return "cuda"


def read_batch(path: Path) -> tuple[list[str], list[str], str]:
    """Identificadores, textos e a impressão digital (sha256 dos bytes) do lote."""
    ids: list[str] = []
    texts: list[str] = []
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for raw in fh:
            digest.update(raw)
            row = json.loads(raw)
            ids.append(row["id"])
            texts.append(row["text"])
    return ids, texts, f"sha256:{digest.hexdigest()}"


def library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for lib in _LIBRARIES:
        try:
            versions[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            versions[lib] = None
    return versions


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_TOKENIZE_STEP = 1024


def token_lengths(model, texts: list[str], window: int) -> list[int]:
    """Quantos tokens de cada seção o modelo enxerga: o comprimento dela,
    com os tokens especiais, cortado na janela do braço."""
    lengths: list[int] = []
    for i in range(0, len(texts), _TOKENIZE_STEP):
        encoded = model.tokenizer(
            texts[i : i + _TOKENIZE_STEP], add_special_tokens=True, truncation=True, max_length=window
        )
        lengths.extend(len(ids) for ids in encoded["input_ids"])
    return lengths


@dataclass(frozen=True)
class LengthOrder:
    """As seções da mais longa para a mais curta. O empate fica na ordem do
    arquivo, para que a mesma entrada dê sempre a mesma ordem."""

    positions: list[int]  # posição no arquivo de cada seção, na ordem de embedding
    texts: list[str]
    lengths: list[int]

    @classmethod
    def of(cls, model, texts: list[str], window: int) -> LengthOrder:
        lengths = token_lengths(model, texts, window)
        positions = sorted(range(len(texts)), key=lambda i: (-lengths[i], i))
        return cls(positions, [texts[i] for i in positions], [lengths[i] for i in positions])


@dataclass
class TokenBudget:
    """Tokens por lote da GPU, com o preenchimento. Cai no recuo por falta de
    memória; quem chamou lê o valor corrente para gravá-lo no checkpoint."""

    tokens: int


def _batch_end(lengths: list[int], start: int, budget: int) -> int:
    """Fim do lote que começa em `start`, com `lengths` em ordem decrescente:
    a primeira seção é a mais longa, e o lote paga o preenchimento até ela.
    Sempre leva ao menos uma seção."""
    end = start + 1
    while end < len(lengths) and (end - start + 1) * lengths[start] <= budget:
        end += 1
    return end


def _is_out_of_memory(exc: BaseException) -> bool:
    """Falta de memória de que um lote menor se recupera.

    `torch.cuda.OutOfMemoryError` é um RuntimeError ("CUDA out of memory.");
    testar pela mensagem dispensa importar o torch e vale para o modelo falso.
    "CUDA error: out of memory" é outra coisa: um erro do driver que inutiliza
    o contexto CUDA, e repetir o lote só daria o mesmo erro.
    """
    message = str(exc).lower()
    return isinstance(exc, RuntimeError) and "out of memory" in message and "cuda error" not in message


def _release_gpu_memory() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _encode(model, spec: ArmSpec, texts: list[str]) -> np.ndarray:
    """Um lote da GPU, normalizado em L2 aqui e não só no modelo: o manifesto
    afirma L2, e os índices usam cosseno."""
    raw = np.asarray(
        model.encode(
            texts,
            batch_size=len(texts),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ),
        dtype=np.float64,
    )
    if raw.shape != (len(texts), spec.dim):
        raise ValueError(f"Braço {spec.name!r}: esperava {(len(texts), spec.dim)}, veio {raw.shape}.")
    return (raw / np.linalg.norm(raw, axis=1, keepdims=True)).astype(np.float32)


def _embed_in_batches(
    model,
    spec: ArmSpec,
    order: LengthOrder,
    start: int,
    budget: TokenBudget,
    log: Callable[[str], None],
) -> Iterator[tuple[int, np.ndarray]]:
    """Embeda as seções de `order` a partir de `start` e gera `(fim, vetores)`
    a cada lote feito.

    Na falta de memória, refaz o mesmo lote com metade do preenchimento dele,
    e o orçamento menor vale até o fim. Uma seção que não cabe sozinha
    encerra a execução: não há lote menor que um.
    """
    texts, lengths = order.texts, order.lengths
    pos = start
    while pos < len(texts):
        end = _batch_end(lengths, pos, budget.tokens)
        try:
            vectors = _encode(model, spec, texts[pos:end])
        except RuntimeError as exc:
            if not _is_out_of_memory(exc):
                raise
            vectors = None
        if vectors is None:
            # Fora do `except`: o traceback segura os tensores do lote que falhou.
            _release_gpu_memory()
            if end - pos == 1:
                raise SystemExit(
                    f"Uma seção de {lengths[pos]} tokens não cabe sozinha na memória da GPU "
                    f"({spec.name}). O que já foi embedado está no checkpoint; feche o que mais "
                    "estiver usando a GPU e rode o mesmo comando de novo."
                )
            budget.tokens = (end - pos) * lengths[pos] // 2
            log(f"[!] {spec.name}: falta de memória na GPU; orçamento do lote cai para {budget.tokens} tokens.")
            continue
        pos = end
        yield end, vectors


class Checkpoint:
    """O progresso de um braço em `<braço>/checkpoint/`: partes `.npy` com os
    vetores já embedados, na ordem de embedding, e um `state.json` que diz
    quantas seções elas cobrem.

    A chave amarra o checkpoint ao braço e à entrada: um checkpoint de outro
    arquivo ou de outra revisão do modelo é descartado, nunca reaproveitado.
    Cada parte é gravada antes do estado que a cita, e os dois por troca
    atômica de arquivo: uma queda no meio deixa o checkpoint anterior válido.
    """

    def __init__(self, directory: Path, key: dict):
        self.dir = directory
        self.key = key
        self.done = 0
        self.token_budget: int | None = None
        self.parts: list[str] = []

    @property
    def _state_path(self) -> Path:
        return self.dir / "state.json"

    def load(self, log: Callable[[str], None]) -> list[np.ndarray]:
        """Os vetores já embedados, em partes; lista vazia se não há o que retomar."""
        if not self._state_path.exists():
            return []
        state = json.loads(self._state_path.read_text())
        if state.get("key") != self.key:
            log(f"[!] Checkpoint em {self.dir} é de outra entrada ou outro modelo; descartado.")
            self.remove()
            return []
        embedded = [np.load(self.dir / part) for part in state["parts"]]
        self.done = state["done"]
        self.token_budget = state["token_budget"]
        self.parts = list(state["parts"])
        return embedded

    def save(self, embedded: list[np.ndarray], done: int, token_budget: int) -> None:
        """Grava `embedded` (os vetores das seções de `self.done` a `done`) e o
        orçamento corrente, que a retomada herda."""
        if not embedded and token_budget == self.token_budget:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        parts = list(self.parts)
        if embedded:
            part = f"part-{self.done:09d}.npy"
            _atomic_write(self.dir / part, lambda fh: np.save(fh, np.concatenate(embedded)))
            parts.append(part)
        state = {
            "key": self.key,
            "done": done,
            "token_budget": token_budget,
            "parts": parts,
        }
        _atomic_write(self._state_path, lambda fh: fh.write(json.dumps(state, indent=2).encode()))
        self.parts = parts
        self.done = done
        self.token_budget = token_budget

    def remove(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


def _atomic_write(path: Path, write: Callable) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        write(fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _is_finished(arm_dir: Path, spec: ArmSpec, fingerprint: str) -> bool:
    """O braço já foi embedado sobre esta entrada? O manifesto é gravado por
    último, então a presença dele marca uma saída completa."""
    manifest_path = arm_dir / "manifest.json"
    if not manifest_path.exists():
        return False
    m = json.loads(manifest_path.read_text())
    return (
        (m.get("arm"), m.get("revision"), m.get("window"), m.get("input_fingerprint"))
        == (spec.name, spec.revision, spec.window, fingerprint)
        and (arm_dir / "vectors.npy").exists()
        and (arm_dir / "ids.json").exists()
    )


def encode_arm(
    spec: ArmSpec,
    input_path: Path,
    out_dir: Path,
    model,
    device: str,
    device_name: str,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    progress: bool = False,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Embeda o lote com `model` (um SentenceTransformer, ou um falso com o
    mesmo `encode` e `tokenizer`) e grava vetores, identificadores e manifesto
    do braço, com os vetores na ordem do arquivo de entrada.

    Retoma do checkpoint do braço quando há um sobre a mesma entrada, e não
    faz nada quando o braço já terminou sobre ela. O resultado é o mesmo de
    uma execução sem interrupção: a ordem de embedding e os lotes dependem só
    da entrada e do orçamento.
    """
    say = log or _silent
    started_at = _now()
    ids, texts, fingerprint = read_batch(input_path)
    arm_dir = out_dir / spec.name
    if _is_finished(arm_dir, spec, fingerprint):
        say(f"[=] {spec.name} já terminou sobre esta entrada em {arm_dir}; nada a fazer.")
        return arm_dir

    order = LengthOrder.of(model, texts, spec.window)

    checkpoint = Checkpoint(
        arm_dir / "checkpoint",
        {
            "arm": spec.name,
            "model": spec.model,
            "revision": spec.revision,
            "window": spec.window,
            "input_fingerprint": fingerprint,
        },
    )
    embedded = checkpoint.load(say)
    resumed_from = checkpoint.done
    if resumed_from:
        say(f"[*] {spec.name}: retomando do checkpoint, {resumed_from} de {len(texts)} seções já feitas.")
    # Um recuo gravado no checkpoint vale na retomada: repetir a falta de
    # memória só custaria tempo.
    budget = TokenBudget(min(token_budget, checkpoint.token_budget or token_budget))

    from tqdm.auto import tqdm

    bar = tqdm(
        total=sum(order.lengths),
        initial=sum(order.lengths[:resumed_from]),
        unit="tok",
        unit_scale=True,
        desc=spec.name,
        disable=not progress,
    )
    pending: list[np.ndarray] = []
    pos = resumed_from
    try:
        for end, vectors in _embed_in_batches(model, spec, order, pos, budget, say):
            pending.append(vectors)
            bar.update(sum(order.lengths[pos:end]))
            bar.set_postfix_str(f"{end}/{len(texts)} seções")
            pos = end
            if pos - checkpoint.done >= checkpoint_every:
                checkpoint.save(pending, pos, budget.tokens)
                embedded.extend(pending)
                pending = []
    except BaseException:
        # Ctrl+C, falta de memória sem saída, qualquer erro: o que foi feito fica.
        checkpoint.save(pending, pos, budget.tokens)
        raise
    finally:
        bar.close()
    embedded.extend(pending)

    in_order = np.concatenate(embedded) if embedded else np.empty((0, spec.dim), dtype=np.float32)
    vectors = np.empty_like(in_order)
    vectors[np.asarray(order.positions, dtype=np.int64)] = in_order

    arm_dir.mkdir(parents=True, exist_ok=True)
    np.save(arm_dir / "vectors.npy", vectors)
    (arm_dir / "ids.json").write_text(json.dumps(ids))
    manifest = {
        "arm": spec.name,
        "model": spec.model,
        "revision": spec.revision,
        "window": spec.window,
        "dim": spec.dim,
        "normalization": "l2",
        "dtype": "float32",
        "libraries": library_versions(),
        "device": device,
        "device_name": device_name,
        "token_budget": token_budget,
        # Depois de um recuo por falta de memória, menor que o pedido.
        "final_token_budget": budget.tokens,
        "sections": len(ids),
        "input_fingerprint": fingerprint,
        "resumed_from": resumed_from,
        "started_at": started_at,
        "finished_at": _now(),
    }
    (arm_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    checkpoint.remove()
    return arm_dir


@dataclass(frozen=True)
class Benchmark:
    arm: str
    sections: int
    seconds: float
    total_sections: int

    @property
    def sections_per_second(self) -> float:
        return self.sections / max(self.seconds, 1e-9)

    @property
    def estimated_seconds(self) -> float:
        return self.total_sections / self.sections_per_second


def _spread(n: int, k: int) -> list[int]:
    """`k` posições espalhadas por `0..n-1`, da primeira à última."""
    if n <= k:
        return list(range(n))
    return [int(i) for i in np.linspace(0, n - 1, k).round()]


def benchmark_arm(
    spec: ArmSpec,
    input_path: Path,
    model,
    sections: int = BENCHMARK_SECTIONS,
    token_budget: int = DEFAULT_TOKEN_BUDGET,
    log: Callable[[str], None] | None = None,
) -> Benchmark:
    """Embeda `sections` seções espalhadas pelo arquivo, do mesmo jeito que a
    execução inteira, e mede a vazão. Não grava nada.

    Espalhadas, e não as primeiras: a vazão depende do comprimento, e as
    primeiras linhas são só as primeiras notas.
    """
    _, texts, _ = read_batch(input_path)
    sample = [texts[i] for i in _spread(len(texts), sections)]
    order = LengthOrder.of(model, sample, spec.window)
    # Aquecimento fora da medida: a primeira chamada paga a inicialização do CUDA.
    if order.texts:
        _encode(model, spec, order.texts[-1:])
    started = time.perf_counter()
    for _ in _embed_in_batches(model, spec, order, 0, TokenBudget(token_budget), log or _silent):
        pass
    return Benchmark(
        arm=spec.name,
        sections=len(sample),
        seconds=time.perf_counter() - started,
        total_sections=len(texts),
    )


def _duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{max(minutes, 1)} min"
    return f"{minutes // 60} h {minutes % 60:02d} min"


def load_model(spec: ArmSpec, device: str):
    """O modelo do braço na revisão fixada, com a janela do braço."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(spec.model, revision=spec.revision, device=device)
    model.max_seq_length = spec.window
    dim = model.get_sentence_embedding_dimension()
    if dim != spec.dim:
        raise ValueError(f"Braço {spec.name!r} declara {spec.dim} dimensões; o modelo tem {dim}.")
    return model


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="O .jsonl exportado no notebook.")
    p.add_argument("--out", type=Path, help="Diretório de saída (um subdiretório por braço).")
    p.add_argument(
        "--arms", nargs="+", choices=list(ARMS), default=list(ARMS), help="Braços a gerar (default: todos)."
    )
    p.add_argument(
        "--benchmark",
        action="store_true",
        help=f"Embeda só {BENCHMARK_SECTIONS} seções por braço e estima a execução inteira; não grava nada.",
    )
    p.add_argument("--cpu", action="store_true", help="Embeda em CPU de propósito, sem CUDA.")
    p.add_argument(
        "--token-budget",
        type=int,
        default=DEFAULT_TOKEN_BUDGET,
        help=f"Tokens por lote da GPU, com o preenchimento (default {DEFAULT_TOKEN_BUDGET}).",
    )
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=DEFAULT_CHECKPOINT_EVERY,
        help=f"Seções entre dois checkpoints (default {DEFAULT_CHECKPOINT_EVERY}).",
    )
    args = p.parse_args(argv)
    if not args.benchmark and args.out is None:
        p.error("--out é obrigatório fora do --benchmark.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import torch
    from tqdm.auto import tqdm

    print(f"[*] torch {torch.__version__} (CUDA {torch.version.cuda})")
    device = pick_device(args.cpu, torch.cuda.is_available())
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"[*] Dispositivo: {device} ({device_name})")

    for name in args.arms:
        spec = ARMS[name]
        print(f"[*] Braço {spec.name}: {spec.model}@{spec.window}")
        model = load_model(spec, device)
        if args.benchmark:
            b = benchmark_arm(spec, args.input, model, token_budget=args.token_budget, log=print)
            print(
                f"[OK] {b.arm}: {b.sections} seções em {b.seconds:.1f} s, "
                f"{b.sections_per_second:.1f} seções/s. Execução inteira ({b.total_sections} seções): "
                f"cerca de {_duration(b.estimated_seconds)}."
            )
        else:
            arm_dir = encode_arm(
                spec,
                args.input,
                args.out,
                model,
                device,
                device_name,
                token_budget=args.token_budget,
                checkpoint_every=args.checkpoint_every,
                progress=True,
                log=tqdm.write,
            )
            manifest = json.loads((arm_dir / "manifest.json").read_text())
            print(
                f"[OK] {manifest['sections']} seções em {arm_dir} "
                f"({manifest['started_at']} → {manifest['finished_at']})."
            )
        del model
        _release_gpu_memory()
    return 0


if __name__ == "__main__":
    sys.exit(main())
