"""Política de recuperação: o que a busca faz com os vizinhos antes de devolvê-los.

A armadilha do Family History (`.scratch/armadilha-family-history/`) tem duas
causas, e cada uma vira uma regra da política, medida no conjunto julgado
antes de virar padrão. Esta é a primeira:

- **Colapso por paciente.** Um histórico copiado entre internações do mesmo
  paciente ocupa várias posições do top-K. Com o colapso ligado, vizinhos do
  mesmo paciente (`subject_id`) com o mesmo texto contam uma vez: fica o de
  maior score, e as cópias sobem ao painel como descartadas. A busca pede
  `COLLAPSE_FACTOR × K` vizinhos para que, depois de colapsar, ainda sobrem K.

A política tem nome, e o nome vai para o log da API e para o arquivo de
julgamentos, como o braço já vai. `BASELINE` é o comportamento de antes das
regras e continua sendo o padrão até a medição decidir outro.

Módulo puro: sem Mongo, sem torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

# Quantas vezes K a busca pede quando colapsa: a folga para as cópias.
COLLAPSE_FACTOR = 3


@dataclass(frozen=True)
class RetrievalPolicy:
    """Uma política de recuperação, identificada pelo nome."""

    name: str
    collapse: bool


BASELINE = RetrievalPolicy("baseline", collapse=False)
COLLAPSE = RetrievalPolicy("collapse", collapse=True)

POLICIES: dict[str, RetrievalPolicy] = {p.name: p for p in (BASELINE, COLLAPSE)}
DEFAULT_POLICY = BASELINE


def get_policy(name: str) -> RetrievalPolicy:
    try:
        return POLICIES[name]
    except KeyError:
        raise ValueError(f"Política {name!r} desconhecida; conhecidas: {', '.join(POLICIES)}.") from None


def search_limit(k: int, policy: RetrievalPolicy, num_candidates: int | None) -> int:
    """Quantos vizinhos pedir ao `$vectorSearch` para devolver K.

    Com colapso, `COLLAPSE_FACTOR × K`, limitado ao pool ANN (`numCandidates`,
    que o `$vectorSearch` exige maior ou igual ao `limit`); na busca exata não
    há pool, e `num_candidates` vem `None`. O limite nunca cai abaixo de K.
    """
    if not policy.collapse:
        return k
    limit = COLLAPSE_FACTOR * k
    if num_candidates is not None:
        limit = min(limit, num_candidates)
    return max(limit, k)


class _Neighbor(Protocol):
    subject_id: int | str
    text: str


N = TypeVar("N", bound=_Neighbor)


def _normalize(text: str) -> str:
    """Espaços colapsados e sem diferença de caixa: a cópia entre internações
    às vezes muda só a quebra de linha."""
    return " ".join(text.split()).casefold()


def collapse_repeats(neighbors: Sequence[N], k: int | None = None) -> tuple[list[N], list[N]]:
    """Os vizinhos, em ordem de rank, separados em mantidos e colapsados.

    A chave é o paciente mais o texto normalizado; o primeiro de cada chave — o
    de maior score, porque a ordem é de rank — fica. Com `k`, a varredura para
    no K-ésimo mantido: as cópias vistas até ali são os colapsados, e o que vem
    depois não foi olhado. Com menos de K distintos, devolve os que houver; não
    completa com cópias.
    """
    kept: list[N] = []
    collapsed: list[N] = []
    seen: set[tuple[str, str]] = set()
    for n in neighbors:
        if k is not None and len(kept) == k:
            break
        key = (str(n.subject_id), _normalize(n.text))
        if key in seen:
            collapsed.append(n)
        else:
            seen.add(key)
            kept.append(n)
    return kept, collapsed
