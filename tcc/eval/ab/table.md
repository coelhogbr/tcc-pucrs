# Tabela do A/B de embeddings

Gerada por `scripts/build_ab_table.py` a partir dos arquivos de resultado desta pasta.
Todas as 18 células: busca exata, pool de 50 seções, K = 1, 3, 5, 10.

## As 18 células

**inglês · acervo de 8k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,812 | 0,750 | 0,833 | 0,917 | 0,917 |
| bge-m3@256 | 0,866 | 0,833 | 0,833 | 0,917 | 1,000 |
| bge-m3@8192 | 0,875 | 0,833 | 0,833 | 1,000 | 1,000 |

**português técnico · acervo de 8k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,394 | 0,333 | 0,417 | 0,417 | 0,500 |
| bge-m3@256 | 0,771 | 0,750 | 0,750 | 0,750 | 0,917 |
| bge-m3@8192 | 0,774 | 0,750 | 0,750 | 0,750 | 0,917 |

**português coloquial · acervo de 8k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,003 | 0,000 | 0,000 | 0,000 | 0,000 |
| bge-m3@256 | 0,420 | 0,417 | 0,417 | 0,417 | 0,417 |
| bge-m3@8192 | 0,421 | 0,417 | 0,417 | 0,417 | 0,417 |

**inglês · recorte de 1k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,882 | 0,833 | 0,917 | 0,917 | 0,917 |
| bge-m3@256 | 0,896 | 0,833 | 0,917 | 1,000 | 1,000 |
| bge-m3@8192 | 0,917 | 0,833 | 1,000 | 1,000 | 1,000 |

**português técnico · recorte de 1k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,528 | 0,417 | 0,583 | 0,583 | 0,750 |
| bge-m3@256 | 0,840 | 0,750 | 0,917 | 0,917 | 0,917 |
| bge-m3@8192 | 0,842 | 0,750 | 0,917 | 0,917 | 1,000 |

**português coloquial · recorte de 1k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,047 | 0,000 | 0,000 | 0,083 | 0,167 |
| bge-m3@256 | 0,439 | 0,417 | 0,417 | 0,417 | 0,500 |
| bge-m3@8192 | 0,443 | 0,417 | 0,417 | 0,417 | 0,500 |

## Efeito do modelo

bge-m3@256 − MiniLM@256: mesma janela de 256 tokens, muda só o modelo.

| idioma | recorte | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---|---:|---:|---:|---:|---:|
| inglês | acervo de 8k | +0,054 | +0,083 | 0,000 | 0,000 | +0,083 |
| português técnico | acervo de 8k | +0,376 | +0,417 | +0,333 | +0,333 | +0,417 |
| português coloquial | acervo de 8k | +0,417 | +0,417 | +0,417 | +0,417 | +0,417 |
| inglês | recorte de 1k | +0,014 | 0,000 | 0,000 | +0,083 | +0,083 |
| português técnico | recorte de 1k | +0,313 | +0,333 | +0,333 | +0,333 | +0,167 |
| português coloquial | recorte de 1k | +0,391 | +0,417 | +0,417 | +0,333 | +0,333 |

## Efeito da janela

bge-m3@8192 − bge-m3@256: mesmo modelo, muda só a janela.

| idioma | recorte | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---|---:|---:|---:|---:|---:|
| inglês | acervo de 8k | +0,009 | 0,000 | 0,000 | +0,083 | 0,000 |
| português técnico | acervo de 8k | +0,003 | 0,000 | 0,000 | 0,000 | 0,000 |
| português coloquial | acervo de 8k | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |
| inglês | recorte de 1k | +0,021 | 0,000 | +0,083 | 0,000 | 0,000 |
| português técnico | recorte de 1k | +0,001 | 0,000 | 0,000 | 0,000 | +0,083 |
| português coloquial | recorte de 1k | +0,004 | 0,000 | 0,000 | 0,000 | 0,000 |

## Rank da primeira nota-alvo por consulta · acervo de 8k

— = nenhuma nota-alvo entre as notas das 50 seções mais próximas.

| id | MiniLM@256 en | bge-m3@256 en | bge-m3@8192 en | MiniLM@256 pt_technical | bge-m3@256 pt_technical | bge-m3@8192 pt_technical | MiniLM@256 pt_colloquial | bge-m3@256 pt_colloquial | bge-m3@8192 pt_colloquial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q01 | 1 | 1 | 1 | — | 1 | 1 | — | — | — |
| q02 | 1 | 1 | 1 | 7 | 1 | 1 | — | 1 | 1 |
| q03 | 1 | 1 | 1 | 1 | 1 | 1 | — | 48 | 43 |
| q04 | 2 | 1 | 1 | 11 | 1 | 1 | 25 | 1 | 1 |
| q05 | — | 7 | 4 | — | 8 | 6 | — | — | — |
| q06 | 1 | 1 | 1 | 1 | 1 | 1 | — | 41 | 40 |
| q07 | 1 | 1 | 1 | 1 | 1 | 1 | — | 1 | 1 |
| q08 | 1 | 1 | 1 | 2 | 1 | 1 | — | — | — |
| q09 | 1 | 1 | 1 | — | — | — | — | — | — |
| q10 | 4 | 4 | 4 | — | 8 | 8 | — | — | — |
| q11 | 1 | 1 | 1 | 1 | 1 | 1 | — | 1 | 1 |
| q12 | 1 | 1 | 1 | — | 1 | 1 | — | 1 | 1 |

## Rank da primeira nota-alvo por consulta · recorte de 1k

— = nenhuma nota-alvo entre as notas das 50 seções mais próximas.

| id | MiniLM@256 en | bge-m3@256 en | bge-m3@8192 en | MiniLM@256 pt_technical | bge-m3@256 pt_technical | bge-m3@8192 pt_technical | MiniLM@256 pt_colloquial | bge-m3@256 pt_colloquial | bge-m3@8192 pt_colloquial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q01 | 1 | 1 | 1 | — | 1 | 1 | 46 | 38 | 20 |
| q02 | 1 | 1 | 1 | 2 | 1 | 1 | — | 1 | 1 |
| q03 | 1 | 1 | 1 | 1 | 1 | 1 | — | 8 | 7 |
| q04 | 1 | 1 | 1 | 2 | 1 | 1 | 4 | 1 | 1 |
| q05 | 12 | 4 | 2 | 7 | 2 | 2 | — | — | — |
| q06 | 1 | 1 | 1 | 1 | 1 | 1 | 49 | 17 | 16 |
| q07 | 1 | 1 | 1 | 1 | 1 | 1 | 14 | 1 | 1 |
| q08 | 1 | 1 | 1 | 1 | 1 | 1 | — | — | — |
| q09 | 1 | 1 | 1 | 49 | 12 | 10 | — | — | — |
| q10 | 2 | 2 | 2 | 17 | 2 | 2 | 17 | 19 | 18 |
| q11 | 1 | 1 | 1 | 1 | 1 | 1 | — | 1 | 1 |
| q12 | 1 | 1 | 1 | 9 | 1 | 1 | 7 | 1 | 1 |
