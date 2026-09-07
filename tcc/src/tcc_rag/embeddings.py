"""Camada de embedding plugavel.

Baseline: `sentence-transformers/all-MiniLM-L6-v2` (384 dims, roda em CPU).
Trocar de modelo e mudar a env var `EMBEDDING_MODEL`. Cada doc guarda seu
`embedding_model` pra vetores de modelos diferentes coexistirem na colecao.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray: ...


@dataclass
class SentenceTransformerEmbedder:
    """Wrapper sobre sentence-transformers. Carrega o modelo no construtor."""

    name: str
    dim: int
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


def load_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> SentenceTransformerEmbedder:
    """Baixa (se preciso) e carrega o modelo. Detecta a dimensao automaticamente."""

    # Import local: so carrega torch quando alguem realmente cria o embedder.
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    dim = model.get_sentence_embedding_dimension()
    return SentenceTransformerEmbedder(name=model_name, dim=dim, _model=model)
