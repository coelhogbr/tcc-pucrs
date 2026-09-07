"""Parser de secoes clinicas de notas de discharge do MIMIC-IV.

Usa uma lista curada de cabecalhos conhecidos para achar os pontos de quebra.
Sub-secoes em ALL_CAPS (ex: ADMISSION PHYSICAL EXAM) ficam na secao pai.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

KNOWN_SECTIONS: tuple[str, ...] = (
    "Service",
    "Allergies",
    "Attending",
    "Chief Complaint",
    "Major Surgical or Invasive Procedure",
    "History of Present Illness",
    "Past Medical History",
    "Social History",
    "Family History",
    "Physical Exam",
    "Pertinent Results",
    "Brief Hospital Course",
    "Medications on Admission",
    "Discharge Medications",
    "Discharge Disposition",
    "Discharge Diagnosis",
    "Discharge Condition",
    "Discharge Instructions",
    "Followup Instructions",
)

# Ordena por tamanho (maiores primeiro) pra "Discharge" nao capturar antes
# de "Discharge Diagnosis".
_SORTED = sorted(KNOWN_SECTIONS, key=len, reverse=True)
_PATTERN = re.compile(
    r"^(" + "|".join(re.escape(name) for name in _SORTED) + r")\s*:",
    flags=re.MULTILINE,
)


@dataclass(frozen=True)
class Section:
    """Uma secao parseada de uma nota."""

    name: str
    order: int
    text: str

    @property
    def char_count(self) -> int:
        return len(self.text)


def parse_sections(text: str) -> list[Section]:
    """Quebra o texto bruto de uma nota em secoes nomeadas.

    O conteudo antes do primeiro cabecalho conhecido vira uma secao 'Header'.
    Secoes vazias sao descartadas.
    """

    matches = list(_PATTERN.finditer(text))
    sections: list[Section] = []

    if matches:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.append(Section(name="Header", order=0, text=preamble))
    else:
        # Nota sem cabecalhos conhecidos: guarda inteira como Header.
        stripped = text.strip()
        if stripped:
            sections.append(Section(name="Header", order=0, text=stripped))
        return sections

    for i, match in enumerate(matches):
        name = match.group(1)
        content_start = match.end()
        content_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[content_start:content_end].strip()
        if content:
            sections.append(Section(name=name, order=len(sections), text=content))

    return sections
