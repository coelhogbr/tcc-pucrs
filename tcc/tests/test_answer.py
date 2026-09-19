"""Testes do modulo puro de montagem da resposta (`tcc_rag.answer`).

Comportamento externo observavel: dado o texto do modelo e uma lista de secoes
recuperadas, qual payload sai. Nada de Mongo, rede ou chave de API.
"""

import re
import unittest

from tcc_rag.answer import build_answer, choose_case_note, no_results_answer, split_answer

# Remocao de tag independente da producao: a invariante nao pode se apoiar na
# funcao que ela verifica.
_SEM_TAG = re.compile(r"\[[^\]]*\]")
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


class CitacaoTest(unittest.TestCase):
    """A remocao de citacao opera sobre a tag e devolve a linha limpa."""

    def test_estilo_clinico_com_citacao_em_toda_linha_preserva_os_bullets(self):
        out = split_answer(
            "O paciente de 52 anos internou por descompensacao [10000032-DS-21#Brief Hospital Course].\n"
            "\n"
            "- Diagnostico: insuficiencia cardiaca [10000032-DS-21#Discharge Diagnosis]\n"
            "- Sodio: 128 mEq/L na admissao [10000032-DS-21#Pertinent Results]\n"
            "- Alta apos sete dias [10000032-DS-21#Brief Hospital Course]\n"
            "\n"
            "O contexto nao cobre o seguimento [10000032-DS-21#Discharge Instructions].",
            style="clinical",
        )

        self.assertEqual(len(out["bullets"]), 3)
        self.assertEqual(
            [b["label"] for b in out["bullets"]],
            ["Diagnostico", "Sodio", ""],
        )
        self.assertIn("insuficiencia cardiaca", out["bullets"][0]["text"])
        self.assertIn("128 mEq/L", out["bullets"][1]["text"])
        self.assertIn("Alta apos sete dias", out["bullets"][2]["text"])

    def test_estilo_leigo_tira_a_tag_e_mantem_a_linha(self):
        out = split_answer(
            "O paciente internou por falta de ar [10000032-DS-21#Chief Complaint].\n"
            "\n"
            "- Causa: o coracao nao bombeava bem [10000032-DS-21#Discharge Diagnosis]\n"
            "\n"
            "Nada no contexto fala do seguimento [10000032-DS-21#Discharge Instructions].",
            style="plain",
        )

        self.assertEqual(out["text"], "O paciente internou por falta de ar.")
        self.assertEqual(
            out["bullets"],
            [{"label": "Causa", "text": "o coracao nao bombeava bem"}],
        )
        self.assertEqual(out["closing"], "Nada no contexto fala do seguimento.")

    def test_estilo_clinico_mantem_a_tag_no_corpo(self):
        out = split_answer(
            "O paciente internou por falta de ar [10000032-DS-21#Chief Complaint].\n"
            "\n"
            "- Causa: insuficiencia cardiaca [10000032-DS-21#Discharge Diagnosis]\n"
            "\n"
            "O contexto nao cobre o seguimento [10000032-DS-21#Discharge Instructions].",
            style="clinical",
        )

        self.assertEqual(
            out["text"],
            "O paciente internou por falta de ar [10000032-DS-21#Chief Complaint].",
        )
        self.assertEqual(
            out["bullets"],
            [{"label": "Causa", "text": "insuficiencia cardiaca [10000032-DS-21#Discharge Diagnosis]"}],
        )
        self.assertEqual(
            out["closing"],
            "O contexto nao cobre o seguimento [10000032-DS-21#Discharge Instructions].",
        )


class RespostaInteiraTest(unittest.TestCase):
    """Todo o texto do modelo chega ao payload, qualquer que seja o formato."""

    def test_resposta_que_comeca_por_bullets_nao_tem_abertura(self):
        out = split_answer(
            "- Diagnostico: insuficiencia cardiaca\n"
            "- Sodio: 128 mEq/L\n"
            "\n"
            "O contexto nao cobre o seguimento."
        )

        self.assertEqual(out["text"], "")
        self.assertEqual(
            out["bullets"],
            [
                {"label": "Diagnostico", "text": "insuficiencia cardiaca"},
                {"label": "Sodio", "text": "128 mEq/L"},
            ],
        )
        self.assertEqual(out["closing"], "O contexto nao cobre o seguimento.")

    def test_dois_blocos_de_bullets_separados_por_prosa_nao_perdem_bullet(self):
        """Nenhum bullet se perde; a prosa do meio desce para o encerramento.

        Limitacao conhecida do contrato de tres campos (`text`/`bullets`/
        `closing`), que o front-end depende e a spec manda preservar: ele nao
        representa prosa intercalada entre dois blocos de bullets.
        """
        out = split_answer(
            "Dois eixos aparecem no caso.\n"
            "\n"
            "- Cardiaco: insuficiencia descompensada\n"
            "- Renal: creatinina 2,1 mg/dL\n"
            "\n"
            "No segundo dia o quadro metabolico entrou em cena.\n"
            "\n"
            "- Sodio: 128 mEq/L\n"
            "- Potassio: 5,4 mEq/L\n"
            "\n"
            "O contexto nao cobre o seguimento."
        )

        self.assertEqual(out["text"], "Dois eixos aparecem no caso.")
        self.assertEqual(
            out["bullets"],
            [
                {"label": "Cardiaco", "text": "insuficiencia descompensada"},
                {"label": "Renal", "text": "creatinina 2,1 mg/dL"},
                {"label": "Sodio", "text": "128 mEq/L"},
                {"label": "Potassio", "text": "5,4 mEq/L"},
            ],
        )
        self.assertEqual(
            out["closing"],
            "No segundo dia o quadro metabolico entrou em cena. "
            "O contexto nao cobre o seguimento.",
        )

    def test_identificador_de_nota_em_prosa_corrente_nao_derruba_a_linha(self):
        out = split_answer(
            "Entre as notas recuperadas, so a 10000032-DS-21 registra dialise.\n"
            "- Achado: dialise intermitente tres vezes por semana\n"
            "Fontes consultadas incluem a nota 10000032-DS-21.",
            style="plain",
        )

        self.assertEqual(
            out["text"], "Entre as notas recuperadas, so a 10000032-DS-21 registra dialise."
        )
        self.assertEqual(
            out["bullets"],
            [{"label": "Achado", "text": "dialise intermitente tres vezes por semana"}],
        )
        self.assertEqual(out["closing"], "Fontes consultadas incluem a nota 10000032-DS-21.")

    def test_nenhum_conteudo_do_modelo_e_descartado(self):
        """Invariante: toda palavra gerada pelo modelo reaparece no payload.

        Cobre os caminhos de montagem de uma so vez — abertura, bullets,
        encerramento, resposta sem estrutura — em vez de um caso por caminho.
        """
        respostas = {
            "so prosa": "Uma resposta em prosa corrida, sem lista nenhuma.",
            "so bullets": "- Um achado\n- Outro achado",
            "abertura e bullets": "Abertura.\n- Um achado\n- Outro achado",
            "bullets e encerramento": "- Um achado\n\nEncerramento da resposta.",
            "citacao em toda linha": (
                "Abertura [10000032-DS-21#Chief Complaint].\n"
                "- Achado: relevante [10000032-DS-21#Discharge Diagnosis]\n"
                "Encerramento [10000032-DS-21#Brief Hospital Course]."
            ),
            "markdown e cabecalho": "## Resumo\n**Destaque** do caso.\n- Achado: `valor`",
            "nota citada em prosa": "A nota 10000032-DS-21 e a unica com dialise.",
        }
        for style in ("plain", "clinical"):
            for nome, resposta in respostas.items():
                with self.subTest(style=style, resposta=nome):
                    out = split_answer(resposta, style=style)
                    payload = " ".join(
                        [out["text"], out["closing"]]
                        + [f"{b['label']} {b['text']}" for b in out["bullets"]]
                    )
                    gerado = resposta if style == "clinical" else _SEM_TAG.sub(" ", resposta)
                    for palavra in re.findall(r"\w+", gerado):
                        self.assertRegex(payload, rf"\b{re.escape(palavra)}\b")

    def test_regua_de_markdown_nao_vira_texto(self):
        out = split_answer("Abertura.\n\n---\n\n- Um achado\n\n***\n\nEncerramento.")

        self.assertEqual(out["text"], "Abertura.")
        self.assertEqual(out["bullets"], [{"label": "", "text": "Um achado"}])
        self.assertEqual(out["closing"], "Encerramento.")

    def test_bullet_que_era_so_citacao_nao_vira_bullet_vazio(self):
        out = split_answer(
            "Abertura.\n"
            "- Achado: relevante [10000032-DS-21#Discharge Diagnosis]\n"
            "- [10000032-DS-21#Pertinent Results]\n",
            style="plain",
        )

        self.assertEqual(out["bullets"], [{"label": "Achado", "text": "relevante"}])

    def test_texto_so_de_marcacao_nao_ressuscita_como_resposta(self):
        out = split_answer("---\n===")

        self.assertEqual(out, {"text": "", "bullets": [], "closing": ""})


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

    def test_o_estilo_chega_ate_a_remocao_de_citacao(self):
        modelo = "Abertura [10000032-DS-21#Chief Complaint].\n- Achado: relevante [10000032-DS-21#Discharge Diagnosis]"

        leigo = build_answer(modelo, [], style="plain")
        clinico = build_answer(modelo, [], style="clinical")

        self.assertEqual(leigo["text"], "Abertura.")
        self.assertEqual(leigo["bullets"], [{"label": "Achado", "text": "relevante"}])
        self.assertEqual(clinico["text"], "Abertura [10000032-DS-21#Chief Complaint].")
        self.assertEqual(
            clinico["bullets"],
            [{"label": "Achado", "text": "relevante [10000032-DS-21#Discharge Diagnosis]"}],
        )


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
