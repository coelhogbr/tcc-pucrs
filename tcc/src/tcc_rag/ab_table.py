"""Tabela do A/B de embeddings: 3 braços × 3 versões de idioma × 2 recortes.

Consolida os 18 arquivos de resultado que `evaluate_retrieval.py --out` grava
(um por célula) numa tabela de MRR e Recall@K, e isola as duas comparações do
desenho (ver `arms.py`):

    efeito do modelo = bge-m3@256  − MiniLM@256   (mesma janela, 256)
    efeito da janela = bge-m3@8192 − bge-m3@256   (mesmo modelo, bge-m3)

Recusa montar a tabela quando falta célula, quando uma célula aparece duas
vezes, quando as células não saíram dos mesmos parâmetros de busca, do mesmo
estado da reescrita da consulta de busca ou das mesmas seções buscáveis em cada
recorte: células assim lado a lado mediriam a busca ou o acervo, não o braço.
Com e sem reescrita são duas tabelas.

Módulo puro: recebe os resultados já lidos do disco, sem Mongo nem torch.
"""

from __future__ import annotations

from dataclasses import dataclass

from tcc_rag.arms import BGE_M3_256, BGE_M3_8192, MINILM_256


@dataclass(frozen=True)
class Language:
    """Uma versão de idioma do gold set: as mesmas 12 consultas e notas-alvo."""

    key: str
    label: str
    gold: str


LANGUAGES: tuple[Language, ...] = (
    Language(key="en", label="inglês", gold="eval/gold_set.json"),
    Language(key="pt_technical", label="português técnico", gold="eval/gold_set_pt_technical.json"),
    Language(key="pt_colloquial", label="português coloquial", gold="eval/gold_set_pt_colloquial.json"),
)

ARM_NAMES: tuple[str, ...] = (MINILM_256.name, BGE_M3_256.name, BGE_M3_8192.name)

CUT_NAMES: tuple[str, ...] = ("full", "first-1000")
_CUT_LABELS = {"full": "acervo de 8k", "first-1000": "recorte de 1k"}

# O que tem de ser igual nas 18 células para que elas sejam comparáveis.
_SEARCH_KEYS = ("pool", "exact", "num_candidates", "k_values")

_LANGUAGE_BY_GOLD = {lang.gold: lang for lang in LANGUAGES}


@dataclass(frozen=True)
class Cell:
    """Uma célula: o agregado de um braço, numa versão de idioma, num recorte."""

    arm: str
    language: str
    cut: str
    mrr: float
    recall_at_k: dict[int, float]
    # Rank da primeira nota-alvo por consulta; None = fora do pool.
    ranks: dict[str, int | None]


@dataclass(frozen=True)
class Effect:
    """A diferença entre dois braços numa versão de idioma e num recorte."""

    mrr: float
    recall_at_k: dict[int, float]


def _cell_from_result(result: dict) -> Cell:
    config = result["config"]
    language = _LANGUAGE_BY_GOLD.get(config["gold"])
    if language is None:
        raise ValueError(
            f"Gold set {config['gold']!r} não é nenhuma das versões de idioma do A/B: "
            f"{', '.join(lang.gold for lang in LANGUAGES)}."
        )
    agg = result["aggregate"]
    return Cell(
        arm=config["arm"],
        language=language.key,
        cut=config["cut"]["name"],
        mrr=agg["mrr"],
        recall_at_k={int(k): v for k, v in agg["mean_recall_at_k"].items()},
        ranks={q["id"]: q["first_relevant_rank"] for q in result["per_query"]},
    )


@dataclass(frozen=True)
class ABTable:
    """As 18 células, os parâmetros de busca e o estado da reescrita da
    consulta de busca que todas compartilham."""

    cells: dict[tuple[str, str, str], Cell]
    search: dict
    query_rewrite: str | None = None
    # O que a busca enxergava em cada recorte: seções e notas com vetor.
    searchable: dict[str, dict] | None = None

    def cell(self, arm: str, language: str, cut: str) -> Cell:
        return self.cells[(arm, language, cut)]

    def _difference(self, minuend: str, subtrahend: str, language: str, cut: str) -> Effect:
        a, b = self.cell(minuend, language, cut), self.cell(subtrahend, language, cut)
        return Effect(
            mrr=a.mrr - b.mrr,
            recall_at_k={k: a.recall_at_k[k] - b.recall_at_k[k] for k in a.recall_at_k},
        )

    def model_effect(self, language: str, cut: str) -> Effect:
        """bge-m3@256 − MiniLM@256: mesma janela, muda só o modelo."""
        return self._difference(BGE_M3_256.name, MINILM_256.name, language, cut)

    def window_effect(self, language: str, cut: str) -> Effect:
        """bge-m3@8192 − bge-m3@256: mesmo modelo, muda só a janela."""
        return self._difference(BGE_M3_8192.name, BGE_M3_256.name, language, cut)


def build_table(results: list[dict]) -> ABTable:
    """Monta a tabela a partir dos arquivos de resultado das 18 células."""
    cells: dict[tuple[str, str, str], Cell] = {}
    search: dict | None = None
    search_origin = ""
    # Um recorte é a mesma lista de notas em todas as células que o usam.
    cut_hashes: dict[str, tuple[str | None, str]] = {}
    # Com e sem reescrita são dois sistemas: cada estado tem a sua tabela.
    rewrites: dict[str | None, str] = {}
    searchable: dict[str, dict] = {}
    for result in results:
        cell = _cell_from_result(result)
        key = (cell.arm, cell.language, cell.cut)
        if key in cells:
            raise ValueError(f"A célula {' · '.join(key)} aparece duas vezes.")
        cells[key] = cell
        cut_hash = result["config"]["cut"].get("note_ids_sha256")
        seen_hash, hash_origin = cut_hashes.setdefault(cell.cut, (cut_hash, " · ".join(key)))
        if cut_hash != seen_hash:
            raise ValueError(
                f"O recorte {cell.cut!r} da célula {' · '.join(key)} tem outra lista de notas "
                f"que o da {hash_origin}."
            )
        # Todo braço de um recorte enxerga as mesmas seções; senão a diferença
        # entre braços mediria o acervo (um braço sem o lote delta, por exemplo).
        seen = searchable.setdefault(cell.cut, result["config"].get("searchable"))
        if result["config"].get("searchable") != seen:
            raise ValueError(
                f"A célula {' · '.join(key)} enxergava {result['config'].get('searchable')} seções buscáveis, "
                f"e outra célula do recorte {cell.cut!r}, {seen}."
            )
        rewrites.setdefault(result["config"].get("query_rewrite"), " · ".join(key))
        if len(rewrites) > 1:
            states = "; ".join(f"{state} na {origin}" for state, origin in rewrites.items())
            raise ValueError(f"Células com estados diferentes da reescrita da consulta de busca: {states}.")
        cell_search = {k: result["config"][k] for k in _SEARCH_KEYS}
        if search is None:
            search, search_origin = cell_search, " · ".join(key)
        elif cell_search != search:
            raise ValueError(
                f"A célula {' · '.join(key)} usou outros parâmetros de busca ({cell_search}) "
                f"que a {search_origin} ({search})."
            )

    expected = [(arm, lang.key, cut) for arm in ARM_NAMES for lang in LANGUAGES for cut in CUT_NAMES]
    missing = [" · ".join(key) for key in expected if key not in cells]
    if missing:
        raise ValueError(f"Faltam células: {'; '.join(missing)}.")
    extra = [" · ".join(key) for key in cells if key not in expected]
    if extra:
        raise ValueError(f"Células fora do desenho do A/B: {'; '.join(extra)}.")

    assert search is not None  # sem resultado nenhum, faltariam as 18 células
    return ABTable(cells=cells, search=search, query_rewrite=next(iter(rewrites)), searchable=searchable)


def _num(value: float) -> str:
    """0.8125 -> "0,812": três casas e vírgula decimal, como o volume escreve."""
    return f"{value:.3f}".replace(".", ",")


def _delta(value: float) -> str:
    """Diferença com sinal explícito; zero sai sem sinal."""
    text = _num(abs(value))
    if text == "0,000":
        return text
    return ("+" if value > 0 else "−") + text


def _search_description(search: dict) -> str:
    kind = "exata" if search["exact"] else f"ANN com {search['num_candidates']} candidatos"
    ks = ", ".join(str(k) for k in search["k_values"])
    return f"busca {kind}, pool de {search['pool']} seções, K = {ks}"


def _count(value: int) -> str:
    """89426 -> "89 426": milhar com espaço, como o volume escreve."""
    return f"{value:,}".replace(",", " ")


_REWRITE_DESCRIPTIONS = {
    "on": "consulta de busca reescrita pelo LLM como frase clínica em inglês (ADR-0005)",
    "off": "sem reescrita: a própria consulta do gold set vai ao embedder",
}


def _provenance_lines(table: ABTable) -> list[str]:
    """O estado da reescrita e o que a busca enxergava em cada recorte."""
    lines = []
    if table.query_rewrite in _REWRITE_DESCRIPTIONS:
        lines.append(f"Reescrita: {_REWRITE_DESCRIPTIONS[table.query_rewrite]}.")
    for cut in CUT_NAMES:
        seen = (table.searchable or {}).get(cut)
        if seen:
            lines.append(
                f"- {_CUT_LABELS[cut]}: {_count(seen['sections'])} seções buscáveis de "
                f"{_count(seen['notes'])} notas"
            )
    return lines


def render_markdown(table: ABTable) -> str:
    """A tabela em Markdown: as 18 células, as duas comparações e o rank por consulta."""
    ks = table.search["k_values"]
    metric_header = "| MRR | " + " | ".join(f"R@{k}" for k in ks) + " |"
    metric_rule = "|---:|" + "---:|" * len(ks)

    lines = [
        "# Tabela do A/B de embeddings",
        "",
        "Gerada por `scripts/build_ab_table.py` a partir dos arquivos de resultado desta pasta.",
        f"Todas as 18 células: {_search_description(table.search)}.",
    ]
    provenance = _provenance_lines(table)
    if provenance:
        lines += [""] + provenance
    lines += [
        "",
        "## As 18 células",
    ]
    for cut in CUT_NAMES:
        for lang in LANGUAGES:
            lines += ["", f"**{lang.label} · {_CUT_LABELS[cut]}**", "", "| braço " + metric_header, "|---" + metric_rule]
            for arm in ARM_NAMES:
                c = table.cell(arm, lang.key, cut)
                values = [_num(c.mrr)] + [_num(c.recall_at_k[k]) for k in ks]
                lines.append(f"| {arm} | " + " | ".join(values) + " |")

    comparisons = (
        (
            "Efeito do modelo",
            f"{BGE_M3_256.name} − {MINILM_256.name}: mesma janela de 256 tokens, muda só o modelo.",
            table.model_effect,
        ),
        (
            "Efeito da janela",
            f"{BGE_M3_8192.name} − {BGE_M3_256.name}: mesmo modelo, muda só a janela.",
            table.window_effect,
        ),
    )
    for title, description, effect_of in comparisons:
        lines += ["", f"## {title}", "", description, "", "| idioma | recorte " + metric_header, "|---|---" + metric_rule]
        for cut in CUT_NAMES:
            for lang in LANGUAGES:
                e = effect_of(lang.key, cut)
                values = [_delta(e.mrr)] + [_delta(e.recall_at_k[k]) for k in ks]
                lines.append(f"| {lang.label} | {_CUT_LABELS[cut]} | " + " | ".join(values) + " |")

    columns = [(lang, arm) for lang in LANGUAGES for arm in ARM_NAMES]
    for cut in CUT_NAMES:
        query_ids = sorted({q for (_, _, c), cell in table.cells.items() if c == cut for q in cell.ranks})
        lines += [
            "",
            f"## Rank da primeira nota-alvo por consulta · {_CUT_LABELS[cut]}",
            "",
            f"— = nenhuma nota-alvo entre as notas das {table.search['pool']} seções mais próximas.",
            "",
            "| id | " + " | ".join(f"{arm} {lang.key}" for lang, arm in columns) + " |",
            "|---|" + "---:|" * len(columns),
        ]
        for q in query_ids:
            row = []
            for lang, arm in columns:
                ranks = table.cell(arm, lang.key, cut).ranks
                if q not in ranks:
                    row.append("n/d")
                else:
                    row.append("—" if ranks[q] is None else str(ranks[q]))
            lines.append(f"| {q} | " + " | ".join(row) + " |")

    return "\n".join(lines) + "\n"
