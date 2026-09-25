"""Testes das contas de capacidade do notebook (`tcc_rag.capacity`).

A troca do braço padrão depende de dois números — latência por pergunta e
memória — e a decisão sobre o acervo completo depende de uma extrapolação. Os
dois precisam sair de conta conferível, não de olho.
"""

import unittest

from tcc_rag.capacity import extrapolate, latency_summary


class LatencySummaryTest(unittest.TestCase):
    def test_reports_the_median_and_the_worst_case(self):
        summary = latency_summary([30.0, 10.0, 20.0, 400.0])

        self.assertEqual(summary["n"], 4)
        self.assertEqual(summary["median_ms"], 25.0)
        self.assertEqual(summary["max_ms"], 400.0)

    def test_refuses_an_empty_series(self):
        # Uma medição sem pergunta nenhuma não pode virar "0 ms" no volume.
        with self.assertRaises(ValueError):
            latency_summary([])


class ExtrapolateTest(unittest.TestCase):
    def test_scales_linearly_with_the_number_of_notes(self):
        got = extrapolate(315.0, measured_notes=8_000, target_notes=331_794)

        # 315 × 331 794 / 8 000 = 13 064,4...
        self.assertAlmostEqual(got.value, 13_064.39, places=2)

    def test_shows_the_arithmetic(self):
        got = extrapolate(315.0, measured_notes=8_000, target_notes=331_794, unit="MB")

        self.assertEqual(got.formula(), "315 MB × 331 794 / 8 000 = 13 064 MB")

    def test_the_shown_arithmetic_reproduces_the_result(self):
        # Quem refaz a conta a partir do que está escrito chega ao mesmo número:
        # 314,1 × 331 794 / 8 000 = 13 027,4; com "314" daria 13 023.
        got = extrapolate(314.1, measured_notes=8_000, target_notes=331_794, unit="MiB")

        self.assertEqual(got.formula(), "314,1 MiB × 331 794 / 8 000 = 13 027 MiB")

    def test_refuses_a_measurement_over_no_notes(self):
        with self.assertRaises(ValueError):
            extrapolate(315.0, measured_notes=0, target_notes=331_794)


if __name__ == "__main__":
    unittest.main()
