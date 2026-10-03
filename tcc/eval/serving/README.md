# O notebook aguenta servir o bge-m3@8192?

Medição do ticket `.scratch/embedding-bge-m3/issues/09-bge-m3-como-braco-padrao.md`: antes
de a interface trocar o MiniLM@256 pelo bge-m3@8192, a memória e a latência por pergunta
precisavam caber num notebook de 7,5 GiB que também roda o Mongo. Os arquivos saem de
`scripts/measure_serving.py`, que carrega o embedder como a API carrega (`load_embedder`,
CPU) e faz a busca que a API faria (ANN, k = 8, 200 candidatos).

Executado em 2026-09-25 no notebook (i5 de 13ª geração, 8 threads, sem GPU, 7 715 MiB de
RAM, 2 048 MiB de swap), contra o acervo de 8k (8 000 notas, 79 178 seções), com as 36
perguntas dos três gold sets (inglês, português técnico e coloquial). O mongot tinha os
quatro índices carregados (legado, MiniLM@256, bge-m3@256, bge-m3@8192), aquecidos com uma
busca exata cada. **A máquina não estava ociosa:** rodavam também outros projetos (uma pilha
Supabase e outros containers, ~1 GiB), navegador e editor, e o swap já estava cheio antes
da medição. Os números são de condição desfavorável, não de bancada limpa.

| | MiniLM@256 | bge-m3@8192 |
|---|---:|---:|
| RSS da API com o embedder carregado, depois das perguntas | 469 MiB | 2 151 MiB |
| ↳ anônima (não sai sem swap) | 297 MiB | 984 MiB |
| ↳ de arquivo (pesos mapeados do cache; o kernel devolve sob pressão) | 172 MiB | 1 168 MiB |
| pico do RSS da API | 469 MiB | 2 239 MiB |
| memória disponível da máquina, antes → depois | 2 639 → 2 372 MiB | 2 629 → 1 677 MiB |
| páginas trocadas com o swap durante a medição (entrada / saída) | 2 353 / 2 178 | 273 / 223 |
| embedding por pergunta, mediana / pior | 14 / 26 ms | 213 / 341 ms |
| `$vectorSearch` por pergunta, mediana / pior | 5 / 45 ms | 213 / 1 452 ms |
| primeira pergunta do processo (fora da série) | 75 ms | 659 ms |
| carga do modelo | 3,7 s | 5,0 s |

O mongot, com os quatro índices carregados: RSS de 1 114 MiB, dos quais 861 MiB são os
arquivos dos índices mapeados; o container do Mongo inteiro (mongod, mongot e page cache)
ocupava 2 681 MiB. Em disco, cada índice ocupa:

| índice | braço | disco |
|---|---|---:|
| `notes_vector_index` | legado | 121 MiB |
| `vector_minilm_256` | MiniLM@256 | 121 MiB |
| `vector_bge_m3_256` | bge-m3@256 | 314 MiB |
| `vector_bge_m3_8192` | bge-m3@8192 | 314 MiB |

## Variação entre rodadas

O bge-m3@8192 foi medido quatro vezes na mesma tarde; a tabela traz a última. Nas quatro, o
embedding teve mediana entre 199 e 220 ms e pior caso entre 301 e 445 ms. A busca variou
bem mais: mediana entre 42 e 213 ms e pior caso entre 481 e 1 452 ms, porque os 314 MiB do
índice disputam o page cache com os 1,2 GiB de pesos mapeados. O RSS da API variou entre
1 784 e 2 298 MiB pelo mesmo motivo: a parte de arquivo cresce e encolhe com a pressão.

Um caso fora da série: depois de derrubar a API, o primeiro processo novo levou **62 s**
na recuperação, relendo pesos e índice do disco com o swap cheio; as repetições levaram
1,6 s (processo frio, com o aquecimento do torch). Por isso a API passou a se aquecer no
startup, antes de responder o `/health` que o `run.sh` espera: medido em 1,8 s.

## Decisão

**Cabe: o braço padrão da interface passa a ser o bge-m3@8192.** Com a API carregada, a
máquina ainda tinha 1,7 GiB disponíveis e não paginou (273 páginas de entrada e 223 de
saída, menos de 1 MiB, e menos do que a rodada do MiniLM, em que o ruído dos outros
processos deu 2 353 / 2 178). O custo real é ~1 GiB de memória anônima a mais que o MiniLM,
e ~0,2 s de embedding por pergunta, contra os segundos que a geração leva de qualquer jeito.
Duas ressalvas. A busca tem pior caso acima de 1 s quando o page cache aperta. E o swap
estava cheio (0 MiB livres) antes e depois das duas rodadas: poucas páginas trocadas, nesse
estado, é indício de que a API não empurrou memória para o swap, não prova; a pressão
aparece na queda de 952 MiB da memória disponível e na oscilação do RSS de arquivo. A
medição que falta é a da máquina só com a pilha do TCC de pé.

Voltar ao MiniLM é só configuração: `EMBEDDING_ARM=MiniLM@256` no `.env`, ou
`./run.sh -- --arm MiniLM@256`.

Revista em 2026-10-03 pela ADR-0006: com a reescrita da consulta de busca, o braço padrão
voltou ao MiniLM@256. A medição acima continua valendo para quem sobe o bge-m3@8192.

## O acervo completo

Linear no número de notas, supondo que as 331 794 notas do discharge do MIMIC-IV têm a
mesma média de seções embedáveis por nota que as 8 000 do acervo (9,9):

| | conta | resultado |
|---|---|---:|
| seções | 79 178 × 331 794 / 8 000 | 3 283 848 |
| índice bge-m3@8192 no mongot (disco, ≈ memória quando carregado) | 314,1 MiB × 331 794 / 8 000 | 13 027 MiB |
| vetores crus do bge-m3 (1 024 × 4 bytes por seção) | 309,3 MiB × 331 794 / 8 000 | 12 828 MiB |
| índice MiniLM@256 no mongot | 121,4 MiB × 331 794 / 8 000 | 5 035 MiB |
| vetores crus do MiniLM (384 × 4 bytes por seção) | 116,0 MiB × 331 794 / 8 000 | 4 811 MiB |

Só o índice do bge-m3@8192 sobre o acervo completo passa de 12,7 GiB, contra 7,5 GiB de RAM
no notebook: não cabe carregado, e servir de disco é o regime que já custou 62 s numa
pergunta. Nem o MiniLM caberia com folga (4,9 GiB, mais a API e o mongod). O acervo
completo, com qualquer dos braços, exige outra máquina ou um índice quantizado; a decisão
fica para depois, como a spec previa.

Arquivos: `embedding_bge_m3_8192.json` e `embedding_minilm_256.json`, com a série por
pergunta em `per_question`.
