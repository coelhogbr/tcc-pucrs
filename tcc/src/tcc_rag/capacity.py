"""Contas de capacidade do notebook que serve o sistema.

A troca do braço padrão depende de medir antes (ticket 09 da spec do bge-m3): a
latência de embedding por pergunta e a memória que a API e o mongot ocupam. A
decisão sobre o acervo completo depende de extrapolar a memória do índice de
8k. Este módulo faz as contas; a medição, que precisa de torch, Mongo e
Docker, mora em `scripts/measure_serving.py`.

Módulo puro: importá-lo não carrega torch, pymongo nem sentence-transformers.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass


def _format_number(x: float, decimals: int = 0) -> str:
    """Como o volume escreve: espaço de milhar e vírgula decimal (13 027; 314,1)."""
    return f"{x:,.{decimals}f}".replace(",", " ").replace(".", ",")


def _decimals(x: float) -> int:
    """Uma casa quando a medida tem fração: a conta mostra o que de fato multiplica."""
    return 0 if float(x).is_integer() else 1


def latency_summary(samples_ms: Sequence[float]) -> dict:
    """Mediana e pior caso de uma série de latências, em milissegundos."""
    if not samples_ms:
        raise ValueError("Nenhuma latência medida: sem série, não há mediana nem pior caso.")
    return {
        "n": len(samples_ms),
        "median_ms": statistics.median(samples_ms),
        "max_ms": max(samples_ms),
    }


@dataclass(frozen=True)
class Extrapolation:
    """Uma medida sobre N notas levada a M notas, com a conta à vista."""

    measured: float
    measured_notes: int
    target_notes: int
    unit: str

    @property
    def value(self) -> float:
        return self.measured * self.target_notes / self.measured_notes

    def formula(self) -> str:
        u = f" {self.unit}" if self.unit else ""
        return (
            f"{_format_number(self.measured, _decimals(self.measured))}{u} × "
            f"{_format_number(self.target_notes)} / {_format_number(self.measured_notes)} = "
            f"{_format_number(self.value)}{u}"
        )


def extrapolate(
    measured: float, *, measured_notes: int, target_notes: int, unit: str = ""
) -> Extrapolation:
    """Extrapola linearmente no número de notas.

    Linear porque o que pesa no índice vetorial é um vetor por seção, e o número
    de seções cresce com o de notas; a conta supõe que o acervo completo tem a
    mesma média de seções embedáveis por nota que o de 8k.
    """
    if measured_notes <= 0:
        raise ValueError("A medida precisa ter sido feita sobre ao menos uma nota.")
    return Extrapolation(measured, measured_notes, target_notes, unit)
