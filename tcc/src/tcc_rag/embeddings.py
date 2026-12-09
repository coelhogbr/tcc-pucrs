"""Camada de embedding plugavel.

O embedder e carregado a partir de um braco (`tcc_rag.arms`): modelo, revisao
fixada e janela vem do registro, nunca de um nome de modelo solto. Usa a GPU
quando o CUDA esta disponivel e a CPU caso contrario; `EMBEDDING_DEVICE` forca
um dispositivo.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from tcc_rag.arms import Arm

# Variavel de ambiente que forca o dispositivo ("cpu", "cuda", "cuda:1"...).
DEVICE_ENV = "EMBEDDING_DEVICE"


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray: ...


@dataclass
class SentenceTransformerEmbedder:
    """Wrapper sobre sentence-transformers. Carrega o modelo no construtor."""

    name: str
    dim: int
    device: str
    _model: object

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        # normalize_embeddings + similaridade cosine no indice = dot product.
        return self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )


def pick_device(override: str | None, cuda_available: bool) -> str:
    """O dispositivo pedido, se houver; senao CUDA quando disponivel, CPU quando nao."""
    if override:
        if override.startswith("cuda") and not cuda_available:
            raise ValueError(f"Dispositivo {override!r} pedido, mas o torch nao enxerga CUDA.")
        return override
    return "cuda" if cuda_available else "cpu"


def load_embedder(arm: Arm) -> SentenceTransformerEmbedder:
    """Carrega o modelo do braco na revisao fixada e com a janela do braco."""

    # Import local: so carrega torch quando alguem realmente cria o embedder.
    import torch
    from sentence_transformers import SentenceTransformer

    chosen = pick_device(os.environ.get(DEVICE_ENV), torch.cuda.is_available())
    model = SentenceTransformer(arm.model, revision=arm.revision, device=chosen)
    # A janela e parte do braco: bge-m3@256 e bge-m3@8192 sao o mesmo modelo.
    model.max_seq_length = arm.window
    dim = model.get_sentence_embedding_dimension()
    if dim != arm.dim:
        raise ValueError(f"Braco {arm.name!r} declara {arm.dim} dimensoes; o modelo tem {dim}.")
    return SentenceTransformerEmbedder(name=arm.model, dim=dim, device=chosen, _model=model)
