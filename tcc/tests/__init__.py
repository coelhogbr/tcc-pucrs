"""Suite de testes do projeto (unittest da biblioteca padrao).

Roda com `python -m unittest discover` a partir da raiz do projeto. Como nao ha
`pyproject.toml`, o pacote `tcc_rag` entra no path aqui — mesmo recurso que os
CLIs de `scripts/` usam.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
