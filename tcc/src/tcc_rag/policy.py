"""Política de recuperação: o que a busca faz com os vizinhos antes de devolvê-los.

A armadilha do Family History (`.scratch/armadilha-family-history/`) tem duas
causas, e cada uma vira uma regra da política, medida no conjunto julgado
antes de virar padrão:

- **Colapso por paciente.** Um histórico copiado entre internações do mesmo
  paciente ocupa várias posições do top-K. Com o colapso ligado, vizinhos do
  mesmo paciente (`subject_id`) com o mesmo texto contam uma vez: fica o de
  maior score, e as cópias sobem ao painel como descartadas. A busca pede
  `COLLAPSE_FACTOR × K` vizinhos para que, depois de colapsar, ainda sobrem K.
- **Family History fora das perguntas sobre o paciente.** O vetor não carrega
  quem é o sujeito: "paciente com câncer de mama" fica perto de "mãe com câncer
  de mama". Com a regra `auto`, a pergunta que não fala de família busca sem
  Family History, e a que fala busca como antes; `always` e `never` ignoram a
  pergunta. A decisão é uma lista fechada de termos (`FAMILY_TERMS`), casados
  por palavra inteira (`searches_family_history`), e a exclusão vai no filtro do `$vectorSearch`, para que
  as vagas liberadas sejam preenchidas pelos próximos vizinhos.

A política tem nome, e o nome vai para o log da API e para o arquivo de
julgamentos, como o braço já vai. `BASELINE` é o comportamento de antes das
regras; o padrão é `SUBJECT`, escolhido com as quatro políticas julgadas
(`docs/adr/0004-politica-de-recuperacao-subject.md`).

Módulo puro: sem Mongo, sem torch.
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

# Quantas vezes K a busca pede quando colapsa: a folga para as cópias.
COLLAPSE_FACTOR = 3

FAMILY_HISTORY = "Family History"

# A regra de Family History: `auto` decide pela pergunta; as outras a ignoram.
AUTO = "auto"
ALWAYS = "always"
NEVER = "never"
FAMILY_HISTORY_RULES: tuple[str, ...] = (AUTO, ALWAYS, NEVER)

# Termos que fazem de uma pergunta uma pergunta sobre a família: parentesco e
# "história familiar". "familiar" e "familial" só entram na expressão, porque
# soltos qualificam a doença do próprio paciente ("hipercolesterolemia
# familiar"); "family history" entra por "family". Ficam de fora os termos que
# também falam do próprio paciente ("child", "criança") e "relative", que
# aparece em "relative risk". Sem acento, "pais" também casa "país": custo
# aceito para que "mae" e "irma" digitados sem acento disparem. Um termo fora da
# lista não dispara: para testar sem ele, a regra é forçada por configuração.
FAMILY_TERMS: dict[str, tuple[str, ...]] = {
    "pt": (
        "família", "familiares", "parente", "parentes",
        "história familiar", "histórico familiar", "antecedente familiar", "antecedentes familiares",
        "mãe", "mães", "pai", "pais", "irmão", "irmãos", "irmã", "irmãs",
        "filho", "filhos", "filha", "filhas", "avô", "avó", "avós",
        "tio", "tios", "tia", "tias", "primo", "primos", "prima", "primas",
        "sobrinho", "sobrinhos", "sobrinha", "sobrinhas", "neto", "netos", "neta", "netas",
    ),
    "en": (
        "family", "familial history", "relatives",
        "mother", "mothers", "father", "fathers", "parent", "parents", "mom", "dad",
        "sibling", "siblings", "brother", "brothers", "sister", "sisters",
        "son", "sons", "daughter", "daughters",
        "grandmother", "grandfather", "grandparent", "grandparents",
        "aunt", "aunts", "uncle", "uncles", "cousin", "cousins",
        "nephew", "nephews", "niece", "nieces",
    ),
}


@dataclass(frozen=True)
class RetrievalPolicy:
    """Uma política de recuperação, identificada pelo nome: o colapso ligado ou
    desligado e a regra de Family History."""

    name: str
    collapse: bool
    family_history: str = ALWAYS

    def __post_init__(self) -> None:
        if self.family_history not in FAMILY_HISTORY_RULES:
            raise ValueError(
                f"Regra de {FAMILY_HISTORY} {self.family_history!r}; conhecidas: "
                f"{', '.join(FAMILY_HISTORY_RULES)}."
            )


BASELINE = RetrievalPolicy("baseline", collapse=False)
COLLAPSE = RetrievalPolicy("collapse", collapse=True)
# As duas seguintes colapsam, para que a comparação com `collapse` meça só a
# regra de Family History: `never` dá o custo de tirá-la sempre, `subject` o
# quanto a regra `auto` devolve a quem pergunta pela família.
NEVER_FAMILY_HISTORY = RetrievalPolicy("never", collapse=True, family_history=NEVER)
SUBJECT = RetrievalPolicy("subject", collapse=True, family_history=AUTO)

POLICIES: dict[str, RetrievalPolicy] = {
    p.name: p for p in (BASELINE, COLLAPSE, NEVER_FAMILY_HISTORY, SUBJECT)
}
DEFAULT_POLICY = SUBJECT


def get_policy(name: str) -> RetrievalPolicy:
    try:
        return POLICIES[name]
    except KeyError:
        raise ValueError(f"Política {name!r} desconhecida; conhecidas: {', '.join(POLICIES)}.") from None


def policy_for(collapse: bool, family_history: str) -> RetrievalPolicy:
    """A política com essas regras: a registrada, se houver, para que o log e o
    arquivo de julgamentos usem o mesmo nome; senão, uma com nome que diz as duas."""
    for policy in POLICIES.values():
        if (policy.collapse, policy.family_history) == (collapse, family_history):
            return policy
    name = f"collapse-{'on' if collapse else 'off'}+family-history-{family_history}"
    return RetrievalPolicy(name, collapse=collapse, family_history=family_history)


def add_policy_arguments(parser: argparse.ArgumentParser) -> None:
    """O `--collapse` e o `--family-history` dos CLIs, com os valores da
    política padrão como default. `policy_from_args` monta a política."""
    parser.add_argument(
        "--collapse",
        choices=["on", "off"],
        default="on" if DEFAULT_POLICY.collapse else "off",
        help="Colapso por paciente: cópias do mesmo texto do mesmo paciente contam uma vez. "
        "Padrão: %(default)s.",
    )
    parser.add_argument(
        "--family-history",
        choices=list(FAMILY_HISTORY_RULES),
        default=DEFAULT_POLICY.family_history,
        help=f"{FAMILY_HISTORY} na busca: 'auto' tira da pergunta que não fala de família; "
        "'always'/'never' forçam. Padrão: %(default)s.",
    )


def policy_from_args(args: argparse.Namespace) -> RetrievalPolicy:
    """A política das opções de `add_policy_arguments`."""
    return policy_for(collapse=args.collapse == "on", family_history=args.family_history)


def _fold(text: str) -> str:
    """Sem acento e sem diferença de caixa: "Mãe" e "mae" são a mesma palavra."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _words(text: str) -> str:
    """As palavras do texto, dobradas e separadas por um espaço, com um espaço
    em cada ponta. A palavra com hífen fica inteira: "prima" não sai de
    "matéria-prima"."""
    return " " + " ".join(re.findall(r"\w+(?:-\w+)*", _fold(text))) + " "


_FAMILY_PHRASES = tuple(_words(term) for terms in FAMILY_TERMS.values() for term in terms)


def asks_about_family(question: str) -> bool:
    """Se a pergunta fala de família: algum termo de `FAMILY_TERMS` aparece como
    palavra inteira — ou palavras inteiras em sequência, na expressão —, sem
    diferença de caixa nem de acento. "tia" em "tiamina" não conta."""
    words = _words(question)
    return any(phrase in words for phrase in _FAMILY_PHRASES)


def searches_family_history(policy: RetrievalPolicy, question: str) -> bool:
    """Se a busca desta pergunta inclui Family History, pela regra da política."""
    if policy.family_history == AUTO:
        return asks_about_family(question)
    return policy.family_history == ALWAYS


def excluded_sections(policy: RetrievalPolicy, question: str) -> tuple[str, ...]:
    """As seções que a busca desta pergunta deixa de fora."""
    return () if searches_family_history(policy, question) else (FAMILY_HISTORY,)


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
