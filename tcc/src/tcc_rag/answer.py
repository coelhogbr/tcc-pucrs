"""Montagem da resposta: do texto do modelo ao payload que o front consome.

Funções puras, no mesmo contrato do módulo de avaliação: não conhecem Mongo,
HTTP nem o SDK de nenhum provider — `tcc_rag.llm`, de onde vem a leitura do
motivo de parada, também não importa SDK nenhum no topo. O servidor HTTP
recupera, chama o LLM e delega tudo o que é transformação de resposta para cá.

Três responsabilidades:

- montar o payload (`build_answer`, `no_results_answer`, `failure_answer`);
- separar o texto do modelo em abertura, bullets e encerramento
  (`split_answer`), tirando markdown e, no estilo leigo, as tags de citação;
- escolher a nota que ancora a resposta no modo caso (`choose_case_note`);
- listar os vizinhos que a busca vetorial devolveu, marcando quais entraram no
  contexto e quais foram descartados (`build_neighbors`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from tcc_rag.llm import is_truncated
from tcc_rag.style import CLINICAL, cites

if TYPE_CHECKING:  # evita puxar pymongo (via retrieval) para dentro do módulo puro
    from tcc_rag.retrieval import RetrievedChunk

# Seções que caracterizam o caso ATUAL (evita escolher a nota por Family/Past History).
PRIMARY_SECTIONS = (
    "Discharge Diagnosis",
    "History of Present Illness",
    "Brief Hospital Course",
    "Chief Complaint",
)
# Margem de score dentro da qual o Discharge Diagnosis ganha do melhor colocado.
DX_SCORE_MARGIN = 0.03

MAX_SNIPPET_CHARS = 240  # recorte do trecho mostrado no painel de fontes

# Estagios do pipeline que podem falhar, como o payload os nomeia para a UI. Um
# erro de geracao nao e um erro de recuperacao: a diferenca entre "nao achei
# nada no corpus" e "o provider recusou a chamada" e o que o pesquisador precisa
# ler na tela.
RETRIEVAL = "retrieval"
GENERATION = "generation"

_CITE_INLINE = re.compile(r"\s*\[[^\]]*\d{3,}-[A-Za-z]{1,4}-\d+[^\]]*\]")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+(.*)$")
_MD_RULE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,}|={3,})\s*$")  # régua: marcação, não conteúdo


def strip_citations(line: str) -> str:
    """Tira as tags `[note_id#section]` da linha e devolve a linha — nunca a elimina."""
    return _CITE_INLINE.sub("", line).strip()


def clean_md(s: str) -> str:
    s = re.sub(r"^#{1,6}\s*", "", s)          # tira marcador de título markdown
    s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
    s = re.sub(r"\*(.*?)\*", r"\1", s)
    return s.replace("`", "").strip()


def split_answer(text: str, style: str = CLINICAL) -> dict:
    """Separa a resposta do LLM em abertura + bullets (markdown) + encerramento.

    Faz o texto render bem na UI: sem bullets, a resposta inteira vai em `text`;
    começando por bullets, `text` sai vazio em vez de virar um parágrafo em branco.
    Nenhuma linha gerada pelo modelo é descartada. No estilo leigo (`plain`) as
    tags `[note_id#section]` saem do corpo — as fontes aparecem no painel —;
    no estilo clínico elas ficam, que é onde a citação é o ponto.
    """
    drop_citations = not cites(style)

    def clean(line: str) -> str:
        return clean_md(strip_citations(line) if drop_citations else line)

    opening: list[str] = []
    bullets: list[dict] = []
    closing: list[str] = []
    stage = "open"
    for line in text.strip().splitlines():
        if _MD_RULE.match(line):  # régua horizontal: marcação, não conteúdo
            continue
        m = _BULLET.match(line)
        item = clean(m.group(1) if m else line)
        if not item:  # sobrou nada depois da limpeza (linha vazia, bullet que era só tag)
            continue
        if m:
            stage = "bullets"
            head, sep, rest = item.partition(": ")
            if sep and len(head) <= 40:
                bullets.append({"label": head, "text": rest.strip()})
            else:
                bullets.append({"label": "", "text": item})
        else:
            (opening if stage == "open" else closing).append(item)
            if stage == "bullets":
                stage = "closing"
    return {
        "text": " ".join(opening),
        "bullets": bullets,
        "closing": " ".join(closing),
    }


def chunk_to_source(ch: RetrievedChunk) -> dict:
    return {
        "title": f"{ch.section} — {ch.note_id}",
        "meta": f"MIMIC-IV discharge • {ch.section} • score {ch.score:.3f}",
        "url": "#",
        "snippet": ch.text.strip().replace("\n", " ")[:MAX_SNIPPET_CHARS],
    }


def chunk_to_neighbor(ch: RetrievedChunk, used: bool) -> dict:
    """Um vizinho como o painel o audita: identificação, score, trecho e marca.

    O trecho vai inteiro, não recortado como em `chunk_to_source`: a expansão no
    front lê daqui, e ir buscar o resto exigiria uma segunda chamada ao backend
    para um texto que já estava na mão.
    """
    return {
        "note_id": ch.note_id,
        "section": ch.section,
        "score": ch.score,
        "text": ch.text.strip(),
        "used": used,
    }


def build_neighbors(
    candidates: Sequence[RetrievedChunk], used: Sequence[RetrievedChunk]
) -> list[dict]:
    """Os candidatos do `$vectorSearch`, na ordem do ranking, marcados um a um.

    Vizinho é candidato devolvido pela busca, tenha ele entrado no contexto ou
    não — é justamente o descartado que torna a escolha auditável. `used` são as
    seções que foram ao prompt; no modo caso elas vêm de uma nota só, e todo
    candidato das outras notas cai como descartado. A marca é por seção, não por
    nota: a seção de uma nota vencedora que não entrou no contexto (o modo caso
    envia só as narrativas) também foi descartada.
    """
    in_context = {(ch.note_id, ch.section) for ch in used}
    return [
        chunk_to_neighbor(ch, (ch.note_id, ch.section) in in_context) for ch in candidates
    ]


def build_answer(
    model_text: str,
    chunks: Sequence[RetrievedChunk],
    style: str = CLINICAL,
    finish_reason: str | None = None,
    candidates: Sequence[RetrievedChunk] = (),
) -> dict:
    """Payload da resposta: texto do modelo estruturado + as seções que o alimentaram.

    `style` é o mesmo que foi ao prompt (`tcc_rag.prompt.build_messages`): decide
    se as tags de citação ficam no corpo ou só no painel de fontes.

    `finish_reason` é o motivo de parada que o provider devolveu. Quando ele diz
    que a geração bateu no teto de tokens, o payload sobe marcado como
    `incomplete` e o front avisa — em vez de apresentar meia resposta como se
    estivesse pronta. Sem motivo de parada a resposta não é marcada: não saber
    que foi cortada não é o mesmo que saber que foi.

    `candidates` são os vizinhos que a busca vetorial devolveu, dos quais
    `chunks` é o subconjunto que alimentou o prompt. Eles sobem em `neighbors`,
    ao lado de `sources` — que continua sendo só o contexto, no formato que o
    front já consome.
    """
    out = split_answer(model_text, style=style)
    out["incomplete"] = is_truncated(finish_reason)
    out["sources"] = [chunk_to_source(ch) for ch in chunks]
    out["neighbors"] = build_neighbors(candidates, chunks)
    return out


def failure_answer(
    stage: str | None,
    message: str,
    chunks: Sequence[RetrievedChunk],
    candidates: Sequence[RetrievedChunk] = (),
) -> dict:
    """Payload de uma etapa que falhou, com o que as etapas anteriores produziram.

    Falhar na geração não apaga o trabalho da recuperação: as seções recuperadas
    sobem em `sources` e o painel lateral as exibe do mesmo jeito. `stage` diz
    qual etapa falhou (`RETRIEVAL` ou `GENERATION`), ou é `None` quando a falha
    não é de nenhuma das duas; `error` traz a mensagem do provider. O corpo fica
    vazio de propósito — o que falhou não respondeu, e texto inventado aqui seria
    pior do que bolha em branco. Os vizinhos sobem pelo mesmo motivo que as
    fontes: quando quem falhou foi a geração, o ranking segue auditável.
    """
    return {
        "text": "",
        "bullets": [],
        "closing": "",
        "incomplete": False,
        "stage": stage,
        "error": message,
        "sources": [chunk_to_source(ch) for ch in chunks],
        "neighbors": build_neighbors(candidates, chunks),
    }


def no_results_answer() -> dict:
    """Payload de quando a recuperação não devolveu nenhuma seção."""
    return {
        "text": "Nenhum trecho relevante foi recuperado no índice para essa consulta.",
        "bullets": [],
        "incomplete": False,
        "sources": [],
        "neighbors": [],
    }


def choose_case_note(candidates: list[RetrievedChunk]) -> RetrievedChunk | None:
    """Escolhe, entre os vizinhos, a seção cuja nota ancora a resposta no modo caso.

    Prefere ancorar no Discharge Diagnosis (o "veredito" da internação) quando
    ele estiver a menos de `DX_SCORE_MARGIN` do melhor score — evita nota onde o
    termo é só menção de passagem (ex: "diabetes" no histórico). Devolve o
    candidato vencedor (o chamador usa `note_id` e `score`), ou None se não
    houver candidato.
    """
    if not candidates:
        return None
    best = next((c for c in candidates if c.section in PRIMARY_SECTIONS), candidates[0])
    dx = next(
        (
            c
            for c in candidates
            if c.section == "Discharge Diagnosis" and c.score >= best.score - DX_SCORE_MARGIN
        ),
        None,
    )
    return dx or best
