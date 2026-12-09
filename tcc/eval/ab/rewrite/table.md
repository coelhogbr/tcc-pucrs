# Tabela do A/B de embeddings

Gerada por `scripts/build_ab_table.py` a partir dos arquivos de resultado desta pasta.
Todas as 18 células: busca exata, pool de 50 seções, K = 1, 3, 5, 10.

Reescrita: consulta de busca reescrita pelo LLM como frase clínica em inglês (ADR-0005).
- acervo de 8k: 89 426 seções buscáveis de 7 990 notas
- recorte de 1k: 11 271 seções buscáveis de 1 000 notas

## As 18 células

**inglês · acervo de 8k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,689 | 0,667 | 0,667 | 0,667 | 0,750 |
| bge-m3@256 | 0,665 | 0,583 | 0,667 | 0,667 | 0,917 |
| bge-m3@8192 | 0,708 | 0,667 | 0,667 | 0,667 | 0,917 |

**português técnico · acervo de 8k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,767 | 0,667 | 0,833 | 0,917 | 0,917 |
| bge-m3@256 | 0,696 | 0,583 | 0,750 | 0,750 | 0,917 |
| bge-m3@8192 | 0,697 | 0,583 | 0,750 | 0,750 | 1,000 |

**português coloquial · acervo de 8k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,494 | 0,333 | 0,583 | 0,583 | 0,750 |
| bge-m3@256 | 0,396 | 0,333 | 0,333 | 0,500 | 0,667 |
| bge-m3@8192 | 0,397 | 0,333 | 0,333 | 0,500 | 0,667 |

**inglês · recorte de 1k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,760 | 0,667 | 0,833 | 0,917 | 0,917 |
| bge-m3@256 | 0,830 | 0,750 | 0,917 | 0,917 | 1,000 |
| bge-m3@8192 | 0,830 | 0,750 | 0,917 | 0,917 | 1,000 |

**português técnico · recorte de 1k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,839 | 0,750 | 0,917 | 0,917 | 0,917 |
| bge-m3@256 | 0,889 | 0,833 | 0,917 | 0,917 | 1,000 |
| bge-m3@8192 | 0,892 | 0,833 | 0,917 | 1,000 | 1,000 |

**português coloquial · recorte de 1k**

| braço | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,792 | 0,667 | 0,917 | 0,917 | 0,917 |
| bge-m3@256 | 0,618 | 0,500 | 0,667 | 0,750 | 0,833 |
| bge-m3@8192 | 0,620 | 0,500 | 0,667 | 0,750 | 0,917 |

## Efeito do modelo

bge-m3@256 − MiniLM@256: mesma janela de 256 tokens, muda só o modelo.

| idioma | recorte | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---|---:|---:|---:|---:|---:|
| inglês | acervo de 8k | −0,024 | −0,083 | 0,000 | 0,000 | +0,167 |
| português técnico | acervo de 8k | −0,070 | −0,083 | −0,083 | −0,167 | 0,000 |
| português coloquial | acervo de 8k | −0,099 | 0,000 | −0,250 | −0,083 | −0,083 |
| inglês | recorte de 1k | +0,070 | +0,083 | +0,083 | 0,000 | +0,083 |
| português técnico | recorte de 1k | +0,050 | +0,083 | 0,000 | 0,000 | +0,083 |
| português coloquial | recorte de 1k | −0,174 | −0,167 | −0,250 | −0,167 | −0,083 |

## Efeito da janela

bge-m3@8192 − bge-m3@256: mesmo modelo, muda só a janela.

| idioma | recorte | MRR | R@1 | R@3 | R@5 | R@10 |
|---|---|---:|---:|---:|---:|---:|
| inglês | acervo de 8k | +0,043 | +0,083 | 0,000 | 0,000 | 0,000 |
| português técnico | acervo de 8k | +0,001 | 0,000 | 0,000 | 0,000 | +0,083 |
| português coloquial | acervo de 8k | +0,002 | 0,000 | 0,000 | 0,000 | 0,000 |
| inglês | recorte de 1k | 0,000 | 0,000 | 0,000 | 0,000 | 0,000 |
| português técnico | recorte de 1k | +0,003 | 0,000 | 0,000 | +0,083 | 0,000 |
| português coloquial | recorte de 1k | +0,002 | 0,000 | 0,000 | 0,000 | +0,083 |

## Rank da primeira nota-alvo por consulta · acervo de 8k

— = nenhuma nota-alvo entre as notas das 50 seções mais próximas.

| id | MiniLM@256 en | bge-m3@256 en | bge-m3@8192 en | MiniLM@256 pt_technical | bge-m3@256 pt_technical | bge-m3@8192 pt_technical | MiniLM@256 pt_colloquial | bge-m3@256 pt_colloquial | bge-m3@8192 pt_colloquial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q01 | 1 | 1 | 1 | 2 | 10 | 10 | 6 | 8 | 8 |
| q02 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 4 | 4 |
| q03 | 1 | 1 | 1 | 1 | 1 | 1 | 17 | — | — |
| q04 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q05 | — | 15 | 15 | — | 11 | 10 | — | — | — |
| q06 | 16 | 2 | 1 | 1 | 2 | 2 | 1 | 21 | 20 |
| q07 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q08 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 5 | 5 |
| q09 | 1 | 6 | 6 | 1 | 2 | 2 | 16 | — | — |
| q10 | 16 | 8 | 8 | 2 | 1 | 1 | 2 | 1 | 1 |
| q11 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q12 | 7 | 8 | 7 | 5 | 6 | 6 | 7 | 8 | 7 |

## Rank da primeira nota-alvo por consulta · recorte de 1k

— = nenhuma nota-alvo entre as notas das 50 seções mais próximas.

| id | MiniLM@256 en | bge-m3@256 en | bge-m3@8192 en | MiniLM@256 pt_technical | bge-m3@256 pt_technical | bge-m3@8192 pt_technical | MiniLM@256 pt_colloquial | bge-m3@256 pt_colloquial | bge-m3@8192 pt_colloquial |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| q01 | 1 | 1 | 1 | 1 | 2 | 2 | 1 | 1 | 1 |
| q02 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 2 | 2 |
| q03 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 8 | 7 |
| q04 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q05 | 12 | 8 | 8 | 15 | 6 | 5 | — | — | — |
| q06 | 5 | 1 | 1 | 1 | 1 | 1 | 1 | 5 | 5 |
| q07 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q08 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q09 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 11 | 10 |
| q10 | 3 | 3 | 3 | 2 | 1 | 1 | 2 | 1 | 1 |
| q11 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| q12 | 2 | 2 | 2 | 2 | 1 | 1 | 2 | 2 | 2 |
