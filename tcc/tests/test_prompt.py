"""Testes da montagem do prompt (`tcc_rag.prompt`).

Comportamento externo observavel: dado o estilo pedido, quais mensagens vao ao
modelo. A seam e `build_messages` — as mensagens sao o contrato com o provider.

As buscas por "manda citar" e "proibe citar" sao locais, independentes das
constantes de producao: um teste nao pode se apoiar no texto que ele verifica.
"""

import re
import unittest

from tcc_rag.prompt import build_messages
from tcc_rag.retrieval import RetrievedChunk

_ORDERS_CITATION = re.compile(r"cite every|use the citation format|must cite", re.I)
_FORBIDS_CITATION = re.compile(r"(do not|don't|never)[^.]*citation", re.I)


def chunk() -> RetrievedChunk:
    """Uma secao recuperada qualquer: o prompt nao decide nada pelo conteudo dela."""
    text = "Acute on chronic systolic heart failure."
    return RetrievedChunk(
        note_id="10000032-DS-21",
        subject_id=10000032,
        section="Discharge Diagnosis",
        section_order=1,
        text=text,
        char_count=len(text),
        score=0.91,
    )


def messages_for(style: str) -> list[dict]:
    return build_messages("O que houve com o paciente?", [chunk()], style=style)


def everything_for(style: str) -> str:
    """Tudo o que o modelo recebe no estilo, as duas mensagens em um texto so."""
    return "\n".join(m["content"] for m in messages_for(style))


def system_for(style: str) -> str:
    """O conteudo da mensagem de sistema montada para o estilo."""
    return next(m["content"] for m in messages_for(style) if m["role"] == "system")


class StyleAwarePromptTest(unittest.TestCase):
    def test_plain_style_omits_the_citation_rule_from_the_system_prompt(self):
        self.assertIsNone(_ORDERS_CITATION.search(system_for("plain")))

    def test_clinical_style_emits_the_citation_rule_in_the_system_prompt(self):
        self.assertRegex(system_for("clinical"), _ORDERS_CITATION)

    def test_no_style_both_orders_and_forbids_citation(self):
        for style in ("plain", "clinical"):
            with self.subTest(style=style):
                everything = everything_for(style)
                orders = bool(_ORDERS_CITATION.search(everything))
                forbids = bool(_FORBIDS_CITATION.search(everything))
                self.assertFalse(orders and forbids, "o modelo recebe ordem e proibicao de citar")

    def test_the_other_rules_hold_in_both_styles(self):
        for style in ("plain", "clinical"):
            system = system_for(style)
            for rule, excerpt in (
                ("responder so pelo contexto", "ONLY based on the provided context"),
                ("admitir contexto insuficiente", "context is insufficient"),
                ("anonimizacao como desconhecido", "Treat these as unknown"),
            ):
                with self.subTest(style=style, rule=rule):
                    self.assertIn(excerpt, system)

    def test_plain_style_forbids_the_tag_instead_of_staying_silent(self):
        """Sem ordem de citar no sistema, a proibicao no usuario segue de pe.

        Sem esta, o criterio de coerencia passaria com o prompt calado nos dois
        lados e o modelo voltaria a citar por conta propria no estilo leigo.
        """
        self.assertRegex(everything_for("plain"), _FORBIDS_CITATION)

    def test_system_rules_are_numbered_without_a_gap(self):
        """A numeracao e o que o modelo le: pular de 2 para 4 sinaliza regra omitida."""
        for style, expected in (("plain", 4), ("clinical", 5)):
            with self.subTest(style=style):
                numbers = [
                    int(n) for n in re.findall(r"^(\d+)\. ", system_for(style), flags=re.M)
                ]
                self.assertEqual(numbers, list(range(1, expected + 1)))
