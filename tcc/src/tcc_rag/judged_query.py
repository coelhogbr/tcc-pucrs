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

Uma consulta só é direcional. O conjunto de consultas (`load_query_set`) mede a
armadilha do Family History — condições do paciente com correlato comum em
história familiar, em português e em inglês —, e `render_trap_report` agrega
os resumos de todas por braço, por idioma e por política de recuperação
(`tcc_rag.policy`). O julgamento pertence à consulta e à seção, não à
política: um vizinho julgado numa política vale nas outras (`merge_neighbors`).

Cada consulta é sobre o paciente ou sobre a família (`about`). Na consulta
sobre o paciente, um vizinho de Family History fala de familiar e nunca é
acerto; na consulta sobre a família, ele é justamente a resposta. Os dois tipos
medem os dois lados da armadilha — quanto Family History atrapalha quem
pergunta pelo paciente e quanto tirá-la custaria a quem pergunta pela
família —, e o relatório nunca os mistura numa média. Com as três políticas
que só diferem na regra de Family History julgadas (`collapse`, `never`,
`subject`), o relatório mostra, nas consultas sobre a família, quanto tirar
Family History sempre custa e quanto a regra `auto` recupera.

Módulo puro: sem Mongo, sem torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

from tcc_rag.ab_table import ARM_NAMES
from tcc_rag.evaluation import precision_at_k, section_fraction
from tcc_rag.policy import COLLAPSE, FAMILY_HISTORY, NEVER_FAMILY_HISTORY, SUBJECT

DEFAULT_K = 10

RELEVANT = "relevant"
NOT_RELEVANT = "not_relevant"
VERDICTS: tuple[str, ...] = (RELEVANT, NOT_RELEVANT)
_VERDICT_LABELS = {RELEVANT: "acerto", NOT_RELEVANT: "erro"}

LANGUAGES: tuple[str, ...] = ("pt", "en")

PATIENT = "patient"
FAMILY = "family"
ABOUT: tuple[str, ...] = (PATIENT, FAMILY)
_ABOUT_LABELS = {PATIENT: "paciente", FAMILY: "família"}
_ABOUT_HEADINGS = {PATIENT: "o paciente", FAMILY: "a família"}
_QUERY_FIELDS: dict[str, str] = {
    "id": "id",
    "title": "título",
    "query": "consulta",
    "condition": "condição",
    "criterion": "critério",
}


@dataclass(frozen=True)
class JudgedQuery:
    """Uma consulta do conjunto julgado: o texto buscado, o idioma, de quem ela
    pergunta (`about`) e o critério de acerto escrito antes de julgar."""

    id: str
    title: str
    query: str
    language: str
    about: str
    condition: str
    criterion: str


def load_query_set(data: dict) -> list[JudgedQuery]:
    """As consultas do conjunto, na ordem do arquivo. Recusa conjunto vazio, id
    repetido, idioma fora de `LANGUAGES`, `about` fora de `ABOUT` e campo em
    branco — um critério em branco deixa o veredito a gosto de quem julga."""
    entries = data.get("queries", [])
    if not entries:
        raise ValueError("Conjunto de consultas vazio.")
    queries, seen = [], set()
    for entry in entries:
        for key, label in _QUERY_FIELDS.items():
            if not str(entry.get(key, "")).strip():
                raise ValueError(f"Consulta {entry.get('id')!r} sem {label}.")
        if entry["id"] in seen:
            raise ValueError(f"A consulta {entry['id']} aparece duas vezes.")
        if entry.get("language") not in LANGUAGES:
            raise ValueError(
                f"Consulta {entry['id']}: idioma {entry.get('language')!r}, esperado um de {LANGUAGES}."
            )
        _check_about(f"Consulta {entry['id']}", entry.get("about"))
        seen.add(entry["id"])
        queries.append(JudgedQuery(**{key: entry[key] for key in (*_QUERY_FIELDS, "language", "about")}))
    return queries


def _check_about(where: str, about: object) -> None:
    if about not in ABOUT:
        raise ValueError(f"{where}: about {about!r}, esperado um de {ABOUT}.")


def patient_of(note_id: str) -> str:
    """O paciente de uma nota: no MIMIC-IV, o `note_id` é `<subject_id>-DS-<n>`."""
    return note_id.split("-", 1)[0]


@dataclass(frozen=True)
class ArmSummary:
    """Precisão@k, fração de uma seção e pacientes distintos no top-k de um braço."""

    arm: str
    k: int
    relevant: int
    precision: float
    from_section: int
    section_fraction: float
    patients: int

    @property
    def patient_fraction(self) -> float:
        return self.patients / self.k


def _validate_neighbors(arm: str, neighbors: list[dict], k: int, about: str) -> None:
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
        # nota traga a amputação do paciente em outra seção. Na consulta sobre
        # a família, é a resposta.
        if about == PATIENT and n["section"] == FAMILY_HISTORY and n["verdict"] == RELEVANT:
            raise ValueError(
                f"{where}: vizinho de {FAMILY_HISTORY} julgado relevante numa consulta sobre o paciente."
            )


def summarize(judged: dict, k: int = DEFAULT_K) -> list[ArmSummary]:
    """Um resumo por braço, na ordem de `ARM_NAMES`. Recusa arquivo incompleto:
    `about` fora de `ABOUT`, braço faltando ou repetido, vizinho sem veredito
    ou sem motivo, rank fora de ordem, Family History julgado relevante numa
    consulta sobre o paciente."""
    about = judged.get("about")
    _check_about("Arquivo de julgamentos", about)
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
        _validate_neighbors(arm, neighbors, k, about)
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
                patients=len({patient_of(n["note_id"]) for n in neighbors[:k]}),
            )
        )
    return summaries


@dataclass(frozen=True)
class ArmAggregate:
    """Um braço sobre várias consultas: médias por consulta e totais de vizinhos."""

    arm: str
    queries: int
    mean_precision: float
    mean_section_fraction: float
    mean_patient_fraction: float
    relevant: int
    from_section: int
    patients: int
    neighbors: int


def aggregate(per_query: list[list[ArmSummary]]) -> list[ArmAggregate]:
    """Um agregado por braço, na ordem de `ARM_NAMES`, a partir do resumo de
    cada consulta (`summarize`). A média é por consulta: cada uma pesa igual,
    tenha o K que tiver."""
    if not per_query:
        raise ValueError("Nenhuma consulta para agregar.")
    by_arm: dict[str, list[ArmSummary]] = {arm: [] for arm in ARM_NAMES}
    for summaries in per_query:
        for s in summaries:
            by_arm[s.arm].append(s)
    return [
        ArmAggregate(
            arm=arm,
            queries=len(items),
            mean_precision=mean(s.precision for s in items),
            mean_section_fraction=mean(s.section_fraction for s in items),
            mean_patient_fraction=mean(s.patient_fraction for s in items),
            relevant=sum(s.relevant for s in items),
            from_section=sum(s.from_section for s in items),
            patients=sum(s.patients for s in items),
            neighbors=sum(s.k for s in items),
        )
        for arm, items in by_arm.items()
    ]


def merge_neighbors(found: list[dict], previous: list[dict]) -> list[dict]:
    """Os vizinhos recém-buscados, com o veredito e o motivo de quem já estava
    julgado. O julgamento pertence à seção (nota + nome da seção), não ao rank
    nem à política: um vizinho que mudou volta sem veredito, e `previous` pode
    juntar os vizinhos de todas as políticas e braços da consulta — um que
    ainda espera veredito em algum deles não apaga o dado noutro."""
    judged = {(n["note_id"], n["section"]): n for n in previous if n.get("verdict") is not None}
    merged = []
    for n in found:
        old = judged.get((n["note_id"], n["section"]), {})
        merged.append({**n, "verdict": old.get("verdict"), "reason": old.get("reason", "")})
    return merged


def _num(value: float) -> str:
    """0.8 -> "0,80": duas casas bastam para dez vizinhos; vírgula decimal."""
    return f"{value:.2f}".replace(".", ",")


def _signed(value: float) -> str:
    """-0.5 -> "−0,50", 0.4 -> "+0,40": a diferença entre políticas, com sinal."""
    # Arredonda antes do sinal: -1e-17 é zero, não "−0,00".
    value = round(value, 2)
    return ("−" if value < 0 else "+") + _num(abs(value))


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def render_markdown(judged: dict, summaries: list[ArmSummary]) -> str:
    """O relatório: precisão@k e fração de Family History por braço, e os
    vizinhos julgados de cada braço para auditoria."""
    k = summaries[0].k
    lines = [
        f"# Consulta julgada: {judged.get('title') or judged['query']}",
        "",
        "Gerado por `scripts/judged_query.py report` a partir do arquivo de julgamentos desta pasta.",
        "",
        f"**Consulta:** \"{judged['query']}\"",
        "",
    ]
    lines += [f"**Sobre:** {_ABOUT_HEADINGS[judged['about']]}", ""]
    if judged.get("criterion"):
        lines += [f"**Critério:** {judged['criterion']}", ""]
    if judged.get("search"):
        lines += [f"**Busca:** {judged['search']}", ""]
    if judged.get("policy"):
        lines += [f"**Política:** {judged['policy']}", ""]
    lines += [
        f"## Precisão@{k} e fração de {FAMILY_HISTORY}",
        "",
        f"| braço | precisão@{k} | acertos | fração de {FAMILY_HISTORY} | de {FAMILY_HISTORY} | "
        "pacientes distintos |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {s.arm} | {_num(s.precision)} | {s.relevant}/{k} | "
            f"{_num(s.section_fraction)} | {s.from_section}/{k} | {s.patients}/{k} |"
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


def _family_rule_cost(
    queries: list[JudgedQuery], per_policy: dict[str, dict[str, list[ArmSummary]]], k: int
) -> list[str]:
    """As linhas da tabela de custo da regra de Family History nas consultas
    sobre a família; nenhuma, se faltar o tipo de consulta ou uma das três
    políticas."""
    family = [q for q in queries if q.about == FAMILY]
    compared = (COLLAPSE.name, NEVER_FAMILY_HISTORY.name, SUBJECT.name)
    if not family or any(name not in per_policy for name in compared):
        return []
    precision = {
        name: {a.arm: a.mean_precision for a in aggregate([per_policy[name][q.id] for q in family])}
        for name in compared
    }
    with_fh, without_fh, auto = compared
    lines = [
        "",
        f"## Consultas sobre a família: custo de tirar {FAMILY_HISTORY}",
        "",
        f"Precisão@{k} média nas {len(family)} consultas sobre a família. As três políticas colapsam "
        f"por paciente e só diferem na regra de {FAMILY_HISTORY}: `{with_fh}` busca sempre com ela, "
        f"`{without_fh}` sempre sem ela e `{auto}` decide pela pergunta. O custo é `{without_fh}` − "
        f"`{with_fh}`; o recuperado, `{auto}` − `{without_fh}`.",
        "",
        f"| braço | {with_fh} | {without_fh} | {auto} | custo de {without_fh} | recuperado por auto |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ARM_NAMES:
        p_with, p_without, p_auto = (precision[name][arm] for name in compared)
        lines.append(
            f"| {arm} | {_num(p_with)} | {_num(p_without)} | {_num(p_auto)} | "
            f"{_signed(p_without - p_with)} | {_signed(p_auto - p_without)} |"
        )
    return lines


def render_trap_report(
    queries: list[JudgedQuery], per_policy: dict[str, dict[str, list[ArmSummary]]]
) -> str:
    """O relatório da armadilha do Family History: primeiro as consultas sobre
    o paciente, depois as sobre a família, cada tipo com a sua tabela — por
    braço e por recorte (todas as consultas do tipo e as de cada idioma), as
    políticas lado a lado, com a precisão@k, a fração de Family History e a
    fração de pacientes distintos médias. Depois, uma linha por consulta e
    política. `per_policy` vai do nome da política aos resumos de cada
    consulta, na ordem em que as políticas devem aparecer. Recusa consulta sem
    julgamento em alguma política.

    Com consultas sobre a família e as políticas `collapse`, `never` e
    `subject` presentes, uma tabela a mais dá, por braço, a precisão@k média
    nessas consultas com Family History, sem ela e com a regra `auto`, o custo
    de tirá-la sempre (`never` − `collapse`) e o que a regra recupera
    (`subject` − `never`). As três colapsam: a diferença é só a regra."""
    if not per_policy:
        raise ValueError("Nenhuma política para relatar.")
    for policy, per_query in per_policy.items():
        missing = [q.id for q in queries if q.id not in per_query]
        if missing:
            raise ValueError(f"Consultas sem julgamento na política {policy}: {', '.join(missing)}.")
    first = next(iter(per_policy.values()))
    k = first[queries[0].id][0].k

    lines = [
        f"# A armadilha do {FAMILY_HISTORY}: consultas julgadas",
        "",
        "Gerado por `scripts/judged_query.py trap` a partir dos arquivos de julgamentos desta pasta.",
        "",
        f"Uma consulta sobre o **paciente** pergunta por uma condição dele que tem correlato comum em "
        f"{FAMILY_HISTORY}: ali um vizinho de {FAMILY_HISTORY} fala de familiar e conta como erro.",
        "",
    ]
    if any(q.about == FAMILY for q in queries):
        lines += [
            f"Uma consulta sobre a **família** pergunta pela mesma condição num familiar: ali "
            f"{FAMILY_HISTORY} é a resposta, e uma seção sobre o próprio paciente conta como erro. "
            "Os dois tipos nunca entram na mesma média.",
            "",
        ]
    lines += [
        f"Políticas de recuperação: {', '.join(per_policy)}. A fração de pacientes distintos é "
        f"quantos pacientes diferentes há entre os {k} vizinhos, sobre {k}.",
    ]

    for about in ABOUT:
        of_kind = [q for q in queries if q.about == about]
        if not of_kind:
            continue
        lines += [
            "",
            f"## Consultas sobre {_ABOUT_HEADINGS[about]}: por braço e política (média por consulta)",
            "",
            f"| braço | recorte | política | consultas | precisão@{k} | acertos | "
            f"fração de {FAMILY_HISTORY} | de {FAMILY_HISTORY} | pacientes distintos |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        groups = [("todas", of_kind)] + [
            (lang, [q for q in of_kind if q.language == lang]) for lang in LANGUAGES
        ]
        rows: dict[str, list[str]] = {arm: [] for arm in ARM_NAMES}
        for label, group in groups:
            if not group:
                continue
            for policy, per_query in per_policy.items():
                for a in aggregate([per_query[q.id] for q in group]):
                    rows[a.arm].append(
                        f"| {a.arm} | {label} | {policy} | {a.queries} | {_num(a.mean_precision)} | "
                        f"{a.relevant}/{a.neighbors} | {_num(a.mean_section_fraction)} | "
                        f"{a.from_section}/{a.neighbors} | {_num(a.mean_patient_fraction)} |"
                    )
        for arm in ARM_NAMES:
            lines += rows[arm]

    lines += _family_rule_cost(queries, per_policy, k)

    lines += [
        "",
        f"## Por consulta (precisão@{k} · fração de {FAMILY_HISTORY} · pacientes distintos)",
        "",
        "| consulta | sobre | idioma | política | " + " | ".join(ARM_NAMES) + " |",
        "|---|---|---|---|" + "---:|" * len(ARM_NAMES),
    ]
    for q in sorted(queries, key=lambda q: ABOUT.index(q.about)):
        for policy, per_query in per_policy.items():
            by_arm = {s.arm: s for s in per_query[q.id]}
            cells = [
                f"{_num(s.precision)} · {_num(s.section_fraction)} · {_num(s.patient_fraction)}"
                for s in (by_arm[arm] for arm in ARM_NAMES)
            ]
            lines.append(
                f"| {_cell(q.query)} | {_ABOUT_LABELS[q.about]} | {q.language} | {policy} | "
                + " | ".join(cells)
                + " |"
            )
    return "\n".join(lines) + "\n"
