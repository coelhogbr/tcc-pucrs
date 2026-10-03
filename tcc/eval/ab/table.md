# Tabela do A/B de embeddings

Gerada por `scripts/build_ab_table.py` a partir dos arquivos de resultado desta pasta.
Todas as 18 células: busca exata, pool de 50 seções, K = 1, 3, 5, 10.

Reescrita: sem reescrita: a própria consulta do gold set vai ao embedder.
- acervo de 8k: 89 426 seções buscáveis de 7 990 notas
- recorte de 1k: 11 271 seções buscáveis de 1 000 notas

## As 18 células

**inglês · acervo de 8k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,734 | 0,667 | 0,750 | 0,750 | 0,917 |
| bge-m3@256 | 0,664 | 0,583 | 0,667 | 0,750 | 0,917 |
| bge-m3@8192 | 0,666 | 0,583 | 0,667 | 0,750 | 0,917 |

**português técnico · acervo de 8k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,261 | 0,083 | 0,417 | 0,500 | 0,583 |
| bge-m3@256 | 0,626 | 0,500 | 0,750 | 0,750 | 0,750 |
| bge-m3@8192 | 0,672 | 0,583 | 0,750 | 0,750 | 0,917 |

**português coloquial · acervo de 8k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,045 | 0,000 | 0,083 | 0,083 | 0,083 |
| bge-m3@256 | 0,232 | 0,167 | 0,250 | 0,417 | 0,417 |
| bge-m3@8192 | 0,232 | 0,167 | 0,250 | 0,417 | 0,417 |

**inglês · recorte de 1k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,839 | 0,750 | 0,917 | 0,917 | 0,917 |
| bge-m3@256 | 0,830 | 0,750 | 0,917 | 0,917 | 1,000 |
| bge-m3@8192 | 0,831 | 0,750 | 0,917 | 0,917 | 1,000 |

**português técnico · recorte de 1k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,541 | 0,417 | 0,667 | 0,667 | 0,667 |
| bge-m3@256 | 0,776 | 0,667 | 0,833 | 0,917 | 0,917 |
| bge-m3@8192 | 0,819 | 0,750 | 0,833 | 0,917 | 0,917 |

**português coloquial · recorte de 1k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,113 | 0,083 | 0,083 | 0,167 | 0,167 |
| bge-m3@256 | 0,348 | 0,250 | 0,417 | 0,417 | 0,417 |
| bge-m3@8192 | 0,351 | 0,250 | 0,417 | 0,417 | 0,417 |

## Efeito do modelo

bge-m3@256 − MiniLM@256: mesma janela de 256 tokens, muda só o modelo.

| idioma | recorte | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---|---:|---:|---:|---:|---:|
| inglês | acervo de 8k | −0,070 | −0,083 | −0,083 | 0,000 | 0,000 |
| português técnico | acervo de 8k | +0,365 | +0,417 | +0,333 | +0,250 | +0,167 |
| português coloquial | acervo de 8k | +0,187 | +0,167 | +0,167 | +0,333 | +0,333 |
| inglês | recorte de 1k | −0,009 | 0,000 | 0,000 | 0,000 | +0,083 |
| português técnico | recorte de 1k | +0,235 | +0,250 | +0,167 | +0,250 | +0,250 |
| português coloquial | recorte de 1k | +0,235 | +0,167 | +0,333 | +0,250 | +0,250 |

## Efeito da janela

bge-m3@8192 − bge-m3@256: mesmo modelo, muda só a janela.

| idioma | recorte | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---|---:|---:|---:|---:|---:|
| inglês | acervo de 8k | +0,002 | 0,000 | 0,000 | 0,000 | 0,000 |
| português técnico | acervo de 8k | +0,046 | +0,083 | 0,000 | 0,000 | +0,167 |
| português coloquial | acervo de 8k | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |
| inglês | recorte de 1k | +0,001 | 0,000 | 0,000 | 0,000 | 0,000 |
| português técnico | recorte de 1k | +0,043 | +0,083 | 0,000 | 0,000 | 0,000 |
| português coloquial | recorte de 1k | +0,003 | 0,000 | 0,000 | 0,000 | 0,000 |

## Rank da primeira nota-alvo por consulta · acervo de 8k

— = nenhuma nota-alvo entre as notas das 50 seções mais próximas.

| id | MiniLM@256 en | bge-m3@256 en | bge-m3@8192 en | MiniLM@256 pt_technical | bge-m3@256 pt_technical | bge-m3@8192 pt_technical | MiniLM@256 pt_colloquial | bge-m3@256 pt_colloquial | bge-m3@8192 pt_colloquial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q01 | 1 | 1 | 1 | — | 3 | 3 | — | — | — |
| q02 | 1 | 1 | 1 | 7 | 2 | 1 | — | 1 | 1 |
| q03 | 1 | 1 | 1 | 1 | 1 | 1 | — | — | — |
| q04 | 2 | 1 | 1 | 14 | 1 | 1 | 25 | 4 | 4 |
| q05 | — | 17 | 15 | — | 11 | 9 | — | — | — |
| q06 | 1 | 2 | 2 | 2 | 1 | 1 | — | — | — |
| q07 | 1 | 1 | 1 | 3 | 1 | 1 | — | 5 | 5 |
| q08 | 1 | 1 | 1 | 3 | 2 | 2 | — | — | — |
| q09 | 1 | 5 | 5 | — | — | — | — | — | — |
| q10 | 6 | 9 | 9 | — | 11 | 8 | — | — | — |
| q11 | 1 | 1 | 1 | 4 | 1 | 1 | — | 1 | 1 |
| q12 | 7 | 10 | 9 | 2 | 1 | 1 | 2 | 3 | 3 |

## Rank da primeira nota-alvo por consulta · recorte de 1k

— = nenhuma nota-alvo entre as notas das 50 seções mais próximas.

| id | MiniLM@256 en | bge-m3@256 en | bge-m3@8192 en | MiniLM@256 pt_technical | bge-m3@256 pt_technical | bge-m3@8192 pt_technical | MiniLM@256 pt_colloquial | bge-m3@256 pt_colloquial | bge-m3@8192 pt_colloquial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q01 | 1 | 1 | 1 | — | 1 | 1 | — | 41 | 22 |
| q02 | 1 | 1 | 1 | 2 | 2 | 1 | — | 1 | 1 |
| q03 | 1 | 1 | 1 | 1 | 1 | 1 | — | 14 | 13 |
| q04 | 1 | 1 | 1 | 3 | 1 | 1 | 4 | 2 | 2 |
| q05 | 15 | 8 | 7 | 11 | 4 | 4 | — | — | — |
| q06 | 1 | 1 | 1 | 1 | 1 | 1 | — | 18 | 17 |
| q07 | 1 | 1 | 1 | 1 | 1 | 1 | 18 | 2 | 2 |
| q08 | 1 | 1 | 1 | 2 | 1 | 1 | — | — | — |
| q09 | 1 | 1 | 1 | 50 | 15 | 13 | — | — | — |
| q10 | 2 | 3 | 3 | 20 | 2 | 2 | 18 | 36 | 35 |
| q11 | 1 | 1 | 1 | 1 | 1 | 1 | — | 1 | 1 |
| q12 | 2 | 2 | 2 | 1 | 1 | 1 | 1 | 1 | 1 |
