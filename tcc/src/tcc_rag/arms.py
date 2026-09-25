"""Registro de braços: a unidade de configuração do embedding.

Um **braço** é uma combinação de modelo de embedding e janela ("bge-m3@8192";
ver `CONTEXT.md`). Este módulo é o único lugar que sabe o campo de vetor, o
índice e a dimensão de cada braço; recuperação, avaliação, API, criação de
índice e script de subida recebem um `Arm` em vez de nome de modelo, nome de
índice e caminho de vetor soltos.

Campo e índice derivam do nome do braço, então dois braços não colidem: um
braço gravando no campo de outro destruiria a linha de base do A/B (ADR-0003).
A exceção é o braço legado, que aponta para o campo e o índice que já existem
no banco e sai quando o MiniLM@256 regerado reproduzir o MRR publicado.

Módulo puro: importá-lo não carrega torch, pymongo nem sentence-transformers.
"""

from __future__ import annotations

import argparse
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field as dc_field

# Variável de ambiente que escolhe o braço quando a linha de comando não escolhe.
ARM_ENV = "EMBEDDING_ARM"

_MINILM = "sentence-transformers/all-MiniLM-L6-v2"
_MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
_BGE_M3 = "BAAI/bge-m3"
_BGE_M3_REVISION = "5617a9f61b028005a4858fdac845db406aefb181"


def _slug(name: str) -> str:
    """"bge-m3@8192" -> "bge_m3_8192": só minúsculas, dígitos e sublinhado."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


@dataclass(frozen=True)
class Arm:
    """Um braço: modelo, revisão fixada, janela em tokens e onde o vetor mora.

    `field` e `index` derivam do nome quando não são passados; só o braço
    legado os passa, para apontar para o que já existe no banco.
    """

    name: str
    model: str
    revision: str
    window: int
    dim: int
    field: str = dc_field(default="")
    index: str = dc_field(default="")

    def __post_init__(self) -> None:
        # frozen: o valor derivado entra por object.__setattr__.
        if not self.field:
            object.__setattr__(self, "field", f"embedding_{_slug(self.name)}")
        if not self.index:
            object.__setattr__(self, "index", f"vector_{_slug(self.name)}")


def make_registry(arms: Iterable[Arm]) -> dict[str, Arm]:
    """Indexa os braços por nome, recusando qualquer colisão no banco.

    Dois braços com o mesmo nome, campo ou índice gravariam um sobre o outro;
    dimensão ou janela não positiva é braço malformado.
    """
    registry: dict[str, Arm] = {}
    fields: dict[str, str] = {}
    indexes: dict[str, str] = {}
    for arm in arms:
        if arm.dim <= 0 or arm.window <= 0:
            raise ValueError(f"Braço {arm.name!r}: dimensão e janela precisam ser positivas.")
        if arm.name in registry:
            raise ValueError(f"Braço {arm.name!r} registrado duas vezes.")
        if arm.field in fields:
            raise ValueError(
                f"Braços {fields[arm.field]!r} e {arm.name!r} gravariam no mesmo campo {arm.field!r}."
            )
        if arm.index in indexes:
            raise ValueError(
                f"Braços {indexes[arm.index]!r} e {arm.name!r} usariam o mesmo índice {arm.index!r}."
            )
        registry[arm.name] = arm
        fields[arm.field] = arm.name
        indexes[arm.index] = arm.name
    return registry


# O vetor que existe hoje: MiniLM na janela nativa dele (256), no campo e no
# índice criados na Fase 2. Nenhuma migração: o braço só dá nome ao que está lá.
LEGACY = Arm(
    name="legacy",
    model=_MINILM,
    revision=_MINILM_REVISION,
    window=256,
    dim=384,
    field="embedding",
    index="notes_vector_index",
)

# Os três braços do A/B. O @256 do bge-m3 isola o efeito do modelo (mesma
# janela do MiniLM); o @8192 isola o efeito da janela (a nativa do bge-m3).
MINILM_256 = Arm(name="MiniLM@256", model=_MINILM, revision=_MINILM_REVISION, window=256, dim=384)
BGE_M3_256 = Arm(name="bge-m3@256", model=_BGE_M3, revision=_BGE_M3_REVISION, window=256, dim=1024)
BGE_M3_8192 = Arm(name="bge-m3@8192", model=_BGE_M3, revision=_BGE_M3_REVISION, window=8192, dim=1024)

REGISTRY: dict[str, Arm] = make_registry([LEGACY, MINILM_256, BGE_M3_256, BGE_M3_8192])
ARMS: tuple[Arm, ...] = tuple(REGISTRY.values())
ARM_NAMES: tuple[str, ...] = tuple(REGISTRY)


def get_arm(name: str) -> Arm:
    """O braço registrado com esse nome; o erro lista os nomes válidos."""
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(f"Braço desconhecido: {name!r}. Válidos: {', '.join(ARM_NAMES)}.") from None


# O braço que a interface usa quando nada é configurado. A troca do MiniLM
# dependeu de medir memória e latência no notebook (ticket 09; os números estão
# em eval/serving/). Voltar ao MiniLM é EMBEDDING_ARM=MiniLM@256, sem código.
DEFAULT_ARM = BGE_M3_8192


def resolve_arm(name: str | None, environ: Mapping[str, str] = os.environ) -> Arm:
    """O braço pedido na linha de comando; senão o da configuração; senão o padrão."""
    return get_arm(name or environ.get(ARM_ENV) or DEFAULT_ARM.name)


def add_arm_argument(parser: argparse.ArgumentParser) -> None:
    """O `--arm` dos CLIs. Default `None`: `resolve_arm` decide depois do
    `load_dotenv`, para que `EMBEDDING_ARM` do `.env` valha."""
    parser.add_argument(
        "--arm",
        choices=ARM_NAMES,
        default=None,
        help=f"Braço de embedding (default: ${ARM_ENV} ou '{DEFAULT_ARM.name}').",
    )


def filter_paths(arm: Arm) -> frozenset[str]:
    """Os campos que o índice do braço aceita como filtro no `$vectorSearch`."""
    return frozenset(
        f["path"] for f in vector_index_definition(arm)["fields"] if f["type"] == "filter"
    )


def vector_index_definition(arm: Arm) -> dict:
    """Definição do índice `$vectorSearch` do braço: o campo e a dimensão dele,
    cosseno (os vetores saem normalizados) e `section`/`note_id` como filtros.

    O legado fica com a definição com que foi criado na Fase 2: recriá-lo não
    pode mudar a linha de base antes de o MiniLM@256 regerado reproduzi-la.
    """
    if arm is LEGACY:
        return {
            "fields": [
                {"type": "vector", "path": arm.field, "numDimensions": arm.dim, "similarity": "cosine"},
                {"type": "filter", "path": "section"},
                {"type": "filter", "path": "embedding_model"},
            ]
        }
    return {
        "fields": [
            {"type": "vector", "path": arm.field, "numDimensions": arm.dim, "similarity": "cosine"},
            {"type": "filter", "path": "section"},
            {"type": "filter", "path": "note_id"},
        ]
    }
