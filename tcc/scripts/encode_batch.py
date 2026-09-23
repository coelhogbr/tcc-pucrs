# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy",
#     "sentence-transformers==3.3.1",
# ]
# ///
"""Codificador do lote: embeda as seções de um `.jsonl` exportado e devolve,
por braço, os vetores, a lista ordenada de identificadores e um manifesto.

Roda no desktop, que não tem o repositório, o Mongo nem o dataset (ADR-0003):
é um arquivo só, com as dependências declaradas acima para o `uv run`, e não
importa nada do pacote do projeto. O mesmo arquivo é importável no notebook,
e é assim que os testes percorrem o ciclo com um modelo falso injetado.

Uso:
    uv run encode_batch.py sections.jsonl --out vetores/ [--arms MiniLM@256] [--cpu]

Sem CUDA visível, recusa começar: embedar em CPU tem de ser pedido com `--cpu`.

Saída, em `<out>/<braço>/`:
    vectors.npy    float32, (seções, dimensão), normalizados em L2
    ids.json       identificadores, na ordem das linhas de `vectors.npy`
    manifest.json  braço, modelo, revisão, janela, dimensão, versões, dispositivo,
                   seções, impressão digital da entrada e horários

Nenhum dos três leva texto clínico.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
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
    )
}

_LIBRARIES = ("numpy", "torch", "transformers", "sentence-transformers")


def pick_device(cpu: bool, cuda_available: bool) -> str:
    """CUDA, ou CPU só se pedida: horas de CPU por engano custam a noite."""
    if cpu:
        return "cpu"
    if not cuda_available:
        raise SystemExit(
            "O torch não enxerga CUDA: sem GPU, este codificador levaria horas por braço.\n"
            "Confira o driver da NVIDIA e se o torch instalado é build CUDA "
            "(python -c \"import torch; print(torch.version.cuda)\").\n"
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


def encode_arm(
    spec: ArmSpec,
    input_path: Path,
    out_dir: Path,
    model,
    device: str,
    device_name: str,
    batch_size: int = 16,
    progress: bool = False,
) -> Path:
    """Embeda o lote com `model` (um SentenceTransformer, ou um falso com o
    mesmo `encode`) e grava vetores, identificadores e manifesto do braço.

    A normalização acontece aqui, e não só no modelo: o manifesto afirma L2, e
    os índices usam cosseno.
    """
    started_at = _now()
    ids, texts, fingerprint = read_batch(input_path)

    raw = np.asarray(
        model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ),
        dtype=np.float64,
    )
    if raw.shape != (len(texts), spec.dim):
        raise ValueError(f"Braço {spec.name!r}: esperava {(len(texts), spec.dim)}, veio {raw.shape}.")
    vectors = (raw / np.linalg.norm(raw, axis=1, keepdims=True)).astype(np.float32)

    arm_dir = out_dir / spec.name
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
        "sections": len(ids),
        "input_fingerprint": fingerprint,
        "started_at": started_at,
        "finished_at": _now(),
    }
    (arm_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return arm_dir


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
    p.add_argument("--out", type=Path, required=True, help="Diretório de saída (um subdiretório por braço).")
    p.add_argument(
        "--arms", nargs="+", choices=list(ARMS), default=list(ARMS), help="Braços a gerar (default: todos)."
    )
    p.add_argument("--cpu", action="store_true", help="Embeda em CPU de propósito, sem CUDA.")
    p.add_argument("--batch-size", type=int, default=16, help="Seções por lote do encode (default 16).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    import torch

    device = pick_device(args.cpu, torch.cuda.is_available())
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"[*] Dispositivo: {device} ({device_name})")

    for name in args.arms:
        spec = ARMS[name]
        print(f"[*] Braço {spec.name}: {spec.model}@{spec.window}")
        model = load_model(spec, device)
        arm_dir = encode_arm(
            spec, args.input, args.out, model, device, device_name, batch_size=args.batch_size, progress=True
        )
        manifest = json.loads((arm_dir / "manifest.json").read_text())
        print(
            f"[OK] {manifest['sections']} seções em {arm_dir} "
            f"({manifest['started_at']} → {manifest['finished_at']})."
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
