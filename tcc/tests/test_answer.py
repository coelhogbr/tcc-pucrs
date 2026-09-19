"""Testes do modulo puro de montagem da resposta (`tcc_rag.answer`).

Comportamento externo observavel: dado o texto do modelo e uma lista de secoes
recuperadas, qual payload sai. Nada de Mongo, rede ou chave de API.
"""

import unittest

from tcc_rag.answer import build_answer, choose_case_note, no_results_answer, split_answer
from tcc_rag.retrieval import RetrievedChunk


def chunk(section: str, score: float, note_id: str = "10000032-DS-21", text: str = "trecho") -> RetrievedChunk:
    """RetrievedChunk com os campos que a montagem usa; o resto e preenchimento."""
    return RetrievedChunk(
        note_id=note_id,
        subject_id=10000032,
        section=section,
        section_order=1,
        text=text,
        char_count=len(text),
        score=score,
    )


class SplitAnswerTest(unittest.TestCase):
    def test_separa_abertura_bullets_e_encerramento(self):
        out = split_answer(
            "O paciente foi internado por insuficiencia cardiaca.\n"
            "\n"
            "- Diagnostico: insuficiencia cardiaca descompensada\n"
            "- Alta apos sete dias\n"
            "\n"
            "O contexto nao cobre o seguimento ambulatorial."
        )

        self.assertEqual(out["text"], "O paciente foi internado por insuficiencia cardiaca.")
        self.assertEqual(
            out["bullets"],
            [
                {"label": "Diagnostico", "text": "insuficiencia cardiaca descompensada"},
                {"label": "", "text": "Alta apos sete dias"},
            ],
        )
        self.assertEqual(out["closing"], "O contexto nao cobre o seguimento ambulatorial.")

    def test_abertura_de_varias_linhas_vira_um_paragrafo(self):
        out = split_answer("Primeira linha.\nSegunda linha.\n\n- Um achado")

        self.assertEqual(out["text"], "Primeira linha. Segunda linha.")
        self.assertEqual(out["closing"], "")

    def test_resposta_sem_bullets_vai_inteira_no_texto(self):
        out = split_answer("Uma resposta curta, em prosa corrida, sem nenhuma lista.")

        self.assertEqual(out["text"], "Uma resposta curta, em prosa corrida, sem nenhuma lista.")
        self.assertEqual(out["bullets"], [])
        self.assertEqual(out["closing"], "")

    def test_marcadores_de_bullet_aceitos(self):
        for linha, esperado in (
            ("- travessao", "travessao"),
            ("* asterisco", "asterisco"),
            ("• ponto", "ponto"),
            ("1. numero com ponto", "numero com ponto"),
            ("2) numero com parentese", "numero com parentese"),
        ):
            with self.subTest(linha=linha):
                out = split_answer(f"Abertura.\n{linha}")
                self.assertEqual(out["bullets"], [{"label": "", "text": esperado}])

    def test_rotulo_longo_demais_nao_vira_label(self):
        rotulo = "Um rotulo bem mais longo do que quarenta caracteres"
        out = split_answer(f"- {rotulo}: detalhe")

        self.assertEqual(out["bullets"], [{"label": "", "text": f"{rotulo}: detalhe"}])

    def test_markdown_de_enfase_e_titulo_sai_do_texto(self):
        out = split_answer("## Resumo\nO paciente tem **diabetes** e *hipertensao*.")

        self.assertEqual(out["text"], "Resumo O paciente tem diabetes e hipertensao.")


class BuildAnswerTest(unittest.TestCase):
    def test_payload_tem_texto_bullets_encerramento_e_fontes(self):
        out = build_answer(
            "Abertura.\n- Achado: relevante\nEncerramento.",
            [chunk("Discharge Diagnosis", 0.912, text="Heart failure\nwith reduced EF")],
        )

        self.assertEqual(
            out,
            {
                "text": "Abertura.",
                "bullets": [{"label": "Achado", "text": "relevante"}],
                "closing": "Encerramento.",
                "sources": [
                    {
                        "title": "Discharge Diagnosis — 10000032-DS-21",
                        "meta": "MIMIC-IV discharge • Discharge Diagnosis • score 0.912",
                        "url": "#",
                        "snippet": "Heart failure with reduced EF",
                    }
                ],
            },
        )

    def test_trecho_da_fonte_e_cortado_em_240_caracteres(self):
        out = build_answer("Resposta.", [chunk("Pertinent Results", 0.5, text="a" * 400)])

        self.assertEqual(out["sources"][0]["snippet"], "a" * 240)

    def test_sem_secoes_recuperadas_o_payload_tem_fontes_vazias(self):
        out = build_answer("Resposta.", [])

        self.assertEqual(out["sources"], [])

    def test_payload_de_recuperacao_vazia_avisa_e_nao_tem_fontes(self):
        out = no_results_answer()

        self.assertEqual(out["bullets"], [])
        self.assertEqual(out["sources"], [])
        self.assertTrue(out["text"])


class ChooseCaseNoteTest(unittest.TestCase):
    def test_discharge_diagnosis_vence_dentro_da_margem(self):
        melhor = chunk("History of Present Illness", 0.90, note_id="nota-hpi")
        dx = chunk("Discharge Diagnosis", 0.88, note_id="nota-dx")

        for score, esperado in ((0.88, "nota-dx"), (0.87, "nota-dx"), (0.869, "nota-hpi"), (0.50, "nota-hpi")):
            with self.subTest(score=score):
                dx.score = score
                vencedor = choose_case_note([melhor, dx])
                self.assertEqual(vencedor.note_id, esperado)

    def test_secao_fora_do_caso_atual_nao_ancora_a_resposta(self):
        vencedor = choose_case_note(
            [
                chunk("Past Medical History", 0.95, note_id="nota-passado"),
                chunk("Brief Hospital Course", 0.80, note_id="nota-curso"),
            ]
        )

        self.assertEqual(vencedor.note_id, "nota-curso")

    def test_sem_secao_do_caso_atual_ancora_no_melhor_score(self):
        vencedor = choose_case_note(
            [
                chunk("Past Medical History", 0.95, note_id="nota-passado"),
                chunk("Family History", 0.80, note_id="nota-familia"),
            ]
        )

        self.assertEqual(vencedor.note_id, "nota-passado")

    def test_sem_candidatos_nao_ha_nota(self):
        self.assertIsNone(choose_case_note([]))


if __name__ == "__main__":
    unittest.main()
