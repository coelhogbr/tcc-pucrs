"""Os estilos de resposta e a unica coisa que eles decidem: a citacao.

Modulo puro, sem dependencia nenhuma — o prompt (`tcc_rag.prompt`), a montagem
da resposta (`tcc_rag.answer`) e o servidor HTTP leem daqui o que "leigo" e
"clinico" significam, em vez de cada um comparar a string por conta propria.

No estilo clinico a citacao `[note_id#section]` e o ponto: o prompt de sistema
manda citar e as tags ficam no corpo. No leigo ela nao e pedida ao modelo e as
fontes aparecem so no painel lateral.
"""

from __future__ import annotations

PLAIN = "plain"
CLINICAL = "clinical"

STYLES = (PLAIN, CLINICAL)


def cites(style: str) -> bool:
    """Se o estilo pede citacao no corpo da resposta.

    Cita tudo o que nao e leigo: a validacao da entrada e do CLI (`--style` tem
    `choices=STYLES`), e assim um estilo novo nasce citando, que e o default
    clinico do pacote.
    """
    return style != PLAIN
