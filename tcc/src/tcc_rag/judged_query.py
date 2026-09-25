"""Consulta julgada: precisão@k sobre vizinhos julgados, por braço.

Uma consulta com muitas notas certas — "paciente diabético que sofreu
amputação" tem 185 no acervo de 8k — não cabe em MRR, feito para uma nota-alvo
única. Ela é medida julgando cada vizinho (a seção, não a nota) quanto a o
**paciente** atender a consulta, e contando no top-k quantos acertam e quantos
vêm de Family History.

O arquivo de julgamentos traz, por braço, os vizinhos em ordem de rank, cada um
com nota, seção, score, veredito e motivo de uma linha. Este módulo o valida,
resume e escreve o relatório; buscar os vizinhos fica em
`scripts/judged_query.py`.

Módulo puro: sem Mongo, sem torch.
"""

from __future__ import annotations

from dataclasses import dataclass

from tcc_rag.ab_table import ARM_NAMES
from tcc_rag.evaluation import precision_at_k, section_fraction

DEFAULT_K = 10
FAMILY_HISTORY = "Family History"

RELEVANT = "relevant"
NOT_RELEVANT = "not_relevant"
VERDICTS: tuple[str, ...] = (RELEVANT, NOT_RELEVANT)
_VERDICT_LABELS = {RELEVANT: "acerto", NOT_RELEVANT: "erro"}


@dataclass(frozen=True)
class ArmSummary:
    """Precisão@k e fração de uma seção no top-k de um braço."""

    arm: str
    k: int
    relevant: int
    precision: float
    from_section: int
    section_fraction: float


def _validate_neighbors(arm: str, neighbors: list[dict], k: int) -> None:
    if len(neighbors) < k:
        raise ValueError(f"{arm}: {len(neighbors)} vizinhos julgados para K={k}.")
    for position, n in enumerate(neighbors, start=1):
        where = f"{arm}, rank {n.get('rank')}"
        if n.get("rank") != position:
            raise ValueError(f"{where}: fora de ordem, esperado rank {position}.")
        if n.get("verdict") not in VERDICTS:
            raise ValueError(f"{where}: veredito {n.get('verdict')!r}, esperado um de {VERDICTS}.")
        if not str(n.get("reason", "")).strip():
            raise ValueError(f"{where}: veredito sem motivo.")
        # Family History fala de um familiar: nunca é o paciente, mesmo que a
        # nota traga a amputação do paciente em outra seção.
        if n["section"] == FAMILY_HISTORY and n["verdict"] == RELEVANT:
            raise ValueError(f"{where}: vizinho de {FAMILY_HISTORY} julgado relevante.")


def summarize(judged: dict, k: int = DEFAULT_K) -> list[ArmSummary]:
    """Um resumo por braço, na ordem de `ARM_NAMES`. Recusa arquivo incompleto:
    braço faltando ou repetido, vizinho sem veredito ou sem motivo, rank fora
    de ordem, Family History julgado relevante."""
    by_arm: dict[str, list[dict]] = {}
    for entry in judged["arms"]:
        if entry["arm"] in by_arm:
            raise ValueError(f"O braço {entry['arm']} aparece duas vezes.")
        by_arm[entry["arm"]] = entry["neighbors"]
    missing = [arm for arm in ARM_NAMES if arm not in by_arm]
    if missing:
        raise ValueError(f"Faltam braços: {', '.join(missing)}.")
    extra = [arm for arm in by_arm if arm not in ARM_NAMES]
    if extra:
        raise ValueError(f"Braços fora do A/B: {', '.join(extra)}.")

    summaries = []
    for arm in ARM_NAMES:
        neighbors = by_arm[arm]
        _validate_neighbors(arm, neighbors, k)
        verdicts = [n["verdict"] == RELEVANT for n in neighbors]
        sections = [n["section"] for n in neighbors]
        precision = precision_at_k(verdicts, k)
        fraction = section_fraction(sections, FAMILY_HISTORY, k)
        summaries.append(
            ArmSummary(
                arm=arm,
                k=k,
                relevant=sum(verdicts[:k]),
                precision=precision,
                from_section=sum(s == FAMILY_HISTORY for s in sections[:k]),
                section_fraction=fraction,
            )
        )
    return summaries


def merge_neighbors(found: list[dict], previous: list[dict]) -> list[dict]:
    """Os vizinhos recém-buscados, com o veredito e o motivo de quem já estava
    julgado. O julgamento pertence à seção (nota + nome da seção), não ao rank:
    um vizinho que mudou volta sem veredito."""
    judged = {(n["note_id"], n["section"]): n for n in previous}
    merged = []
    for n in found:
        old = judged.get((n["note_id"], n["section"]), {})
        merged.append({**n, "verdict": old.get("verdict"), "reason": old.get("reason", "")})
    return merged


def _num(value: float) -> str:
    """0.8 -> "0,80": duas casas bastam para dez vizinhos; vírgula decimal."""
    return f"{value:.2f}".replace(".", ",")


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def render_markdown(judged: dict, summaries: list[ArmSummary]) -> str:
    """O relatório: precisão@k e fração de Family History por braço, e os
    vizinhos julgados de cada braço para auditoria."""
    k = summaries[0].k
    lines = [
        "# Consulta julgada: paciente diabético com amputação",
        "",
        "Gerado por `scripts/judged_query.py report` a partir do arquivo de julgamentos desta pasta.",
        "",
        f"**Consulta:** \"{judged['query']}\"",
        "",
    ]
    if judged.get("criterion"):
        lines += [f"**Critério:** {judged['criterion']}", ""]
    if judged.get("search"):
        lines += [f"**Busca:** {judged['search']}", ""]
    lines += [
        f"## Precisão@{k} e fração de {FAMILY_HISTORY}",
        "",
        f"| braço | precisão@{k} | acertos | fração de {FAMILY_HISTORY} | de {FAMILY_HISTORY} |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s.arm} | {_num(s.precision)} | {s.relevant}/{k} | "
            f"{_num(s.section_fraction)} | {s.from_section}/{k} |"
        )

    neighbors_by_arm = {entry["arm"]: entry["neighbors"] for entry in judged["arms"]}
    lines += ["", "## Vizinhos julgados"]
    for s in summaries:
        lines += [
            "",
            f"**{s.arm}**",
            "",
            "| rank | nota | seção | score | veredito | motivo |",
            "|---:|---|---|---:|---|---|",
        ]
        for n in neighbors_by_arm[s.arm][:k]:
            score = f"{n['score']:.4f}".replace(".", ",")
            lines.append(
                f"| {n['rank']} | {n['note_id']} | {_cell(n['section'])} | "
                f"{score} | {_VERDICT_LABELS[n['verdict']]} | {_cell(n['reason'])} |"
            )
    return "\n".join(lines) + "\n"
