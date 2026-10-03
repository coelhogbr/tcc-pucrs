# A/B de embeddings: 3 braços × 3 idiomas × 2 recortes

Tickets `.scratch/embedding-bge-m3/issues/07-tabela-do-ab.md` e
`.scratch/nota-do-caso/issues/04-refazer-ab-e-julgados.md`. As tabelas consolidadas estão em
[`table.md`](table.md) (sem reescrita) e [`rewrite/table.md`](rewrite/table.md) (com ela);
esta nota diz como foram produzidas e o que sustentam.

## Como foi produzida

Executado em 2026-10-03, no notebook (CPU), contra o acervo de 8k do Mongo local, depois do
ticket 03 de `.scratch/nota-do-caso/`: Discharge Diagnosis e Chief Complaint passaram a ter
vetor a partir de 3 caracteres, e o acervo buscável foi de 79 178 para **89 426 seções**
(7 990 notas) em cada braço. A primeira tabela, de 2026-09-25, foi medida no acervo antigo e
está no histórico do git.

- **Braços:** MiniLM@256, bge-m3@256 e bge-m3@8192, nas revisões fixadas no registro de braços.
- **Idiomas:** `eval/gold_set.json` (inglês), `eval/gold_set_pt_technical.json` e
  `eval/gold_set_pt_colloquial.json` — as mesmas 12 consultas, com a mesma nota-alvo cada.
- **Recortes:** o acervo de 8k e o recorte de 1k, como filtro de `note_id` dentro do vector
  search. O recorte lista as notas das 1 000 primeiras linhas do discharge (`notes: 1000` no
  arquivo); todas têm seção com vetor, 11 271 seções.
- **Busca, igual nas 18 células:** exata, pool de 50 seções colapsadas em notas, K = 1, 3, 5
  e 10. A busca exata foi escolhida porque, com ANN e 200 candidatos, o MiniLM@256 sobre 8k
  não reproduz o MRR publicado por causa do grafo HNSW, não do vetor
  (`../validation/README.md`); com ela, a busca sai do A/B como variável.
- **Reescrita da consulta de busca (ADR-0005):** duas tabelas. [`table.md`](table.md) é sem
  reescrita — a consulta do gold set vai ao embedder. [`rewrite/table.md`](rewrite/table.md)
  é com ela: cada consulta foi reescrita uma vez pelo LLM da geração (`claude-sonnet-5`,
  nenhuma no recuo) e a mesma frase vale nas 18 células
  (`rewrite/search_queries/gold_sets.json`), para que a diferença entre braços não meça a
  variação do LLM.

Cada célula tem um arquivo `<braço>_<idioma>_<recorte>.json`, com a procedência completa em
`config` (braço, modelo, revisão, janela, campo, índice, gold set, recorte com o hash da lista
de notas, parâmetros da busca, estado da reescrita e o que a busca enxergava em `searchable`)
e, por consulta, a consulta de busca, o rank e o top-10. `build_ab_table.py` recusa juntar
células com estados diferentes da reescrita ou que enxergavam outras seções no mesmo recorte.

## O que a tabela sustenta

- **Os diagnósticos curtos derrubaram o MRR de nota-alvo única.** Sem reescrita, o bge-m3@8192
  em inglês foi de 0,875 para 0,666 no acervo de 8k, e o coloquial de 0,421 para 0,232. Os
  vizinhos que passaram à frente são Discharge Diagnosis e Chief Complaint curtos de outros
  pacientes com a condição principal da consulta: para "Pulmonary embolism occurring together
  with superficial thrombophlebitis" (q09), quatro notas de outros pacientes passam à frente
  por um Chief Complaint ou Discharge Diagnosis curto de embolia pulmonar; para a
  diverticulite recorrente (q12), oito notas, sete delas por um diagnóstico curto de
  diverticulite. O gold set tem uma
  nota-alvo por consulta, e essas notas contam como erro, embora o paciente tenha a
  condição. Para o modo caso, que precisa de um paciente com a condição, isso é acerto
  (`../case_note/`).
- **Sem reescrita, o efeito do modelo continua sendo do idioma.** Na mesma janela de 256
  tokens, trocar o MiniLM pelo bge-m3 soma 0,365 de MRR em português técnico e 0,187 em
  português coloquial no acervo de 8k (0,235 e 0,235 no recorte de 1k). Em inglês, o bge-m3
  fica 0,070 abaixo (0,009 no 1k).
- **Sem reescrita, o MiniLM não atende quem pergunta em português coloquial.** No acervo de
  8k, 10 das 12 consultas coloquiais não trazem a nota-alvo entre as notas das 50 seções mais
  próximas, e o MRR é 0,045.
- **Com reescrita, o idioma deixa de separar os braços, e o MiniLM passa o bge-m3.** A
  consulta de busca é inglês clínico em todas as versões, e o MiniLM vai de 0,045 para 0,494
  no coloquial e de 0,261 para 0,767 no técnico, no acervo de 8k. O bge-m3@8192 vai de 0,232
  para 0,397 e de 0,672 para 0,697. No acervo de 8k, o MiniLM fica à frente nas duas versões
  em português (0,494 e 0,767 contra 0,397 e 0,697) e 0,019 atrás do bge-m3@8192 em inglês.
- **A reescrita não fecha a distância entre o coloquial e o técnico.** Com ela, o
  bge-m3@8192 fica em 0,397 no coloquial contra 0,697 no técnico; 3 das 12 consultas
  coloquiais (q03, q05 e q09) seguem sem a nota-alvo no pool, contra 7 sem reescrita. A
  frase reescrita do coloquial perde detalhes que o técnico tinha.
- **O efeito da janela segue pequeno.** Com o mesmo modelo, passar de 256 para 8 192 tokens
  muda o MRR em no máximo 0,046 sem reescrita e 0,043 com ela, e toda a diferença de
  Recall@K cabe em até duas consultas (0,167 = 2/12).

## O que a tabela não sustenta

- **Nenhuma diferença aqui é estatisticamente significativa.** São 12 consultas por versão
  de idioma, cada uma com uma única nota-alvo; uma consulta que sobe do rank 2 para o 1 move
  o MRR em 0,042, e uma que entra ou sai do top-K move o Recall@K em 0,083. Os resultados
  são direcionais, não conclusivos. As três versões de idioma não são amostras
  independentes: são as mesmas 12 notas-alvo.
- **Que a janela não importa.** As consultas do gold set foram derivadas da seção
  *Discharge Diagnosis*, que tende a ser curta e caber inteira na janela de 256. A hipótese,
  não testada, é que o gold set não tem consulta cuja resposta more no texto que a janela de
  256 corta (a spec mediu que só 53,6% do texto do acervo entra num vetor de 256 tokens). Medir o efeito
  da janela pede consultas ancoradas em seções longas, como *Brief Hospital Course*.
- **Os mesmos números com ANN.** A tabela é de busca exata; o sistema em uso consulta com
  ANN, e no acervo de 8k o ANN com 200 candidatos já mudou o rank de uma consulta do
  MiniLM@256 (`../validation/README.md`). Para os braços bge-m3 isso não foi medido.
- **Que o MiniLM é o melhor braço com reescrita.** O gold set mede uma nota-alvo por consulta
  e foi escrito a partir de Discharge Diagnosis; o modo caso consome a nota de um paciente com
  a condição, e é a métrica nota do caso correta (`../case_note/`) que mede isso. Ela ainda
  não foi rodada com o MiniLM e a reescrita.
- **Generalização para o acervo completo.** Os números são de 8k e de 1k notas, de 331 794.
- **Qualidade de resposta.** A tabela mede a recuperação, não a resposta gerada.

## O que o bge-m3 não resolveu: a armadilha do Family History

O ganho acima é sobre achar a nota-alvo. Ele não diz de quem a seção recuperada fala. Numa
pergunta por uma condição do paciente, parte do top-10 vem de *Family History*, que fala de
um familiar e não responde a pergunta. No acervo novo, sem as regras, a fração é de
0,20–0,21 nos dois braços bge-m3 e 0,31 no MiniLM@256, com precisão@10 de 0,38–0,39 nos
três (`../judged/family_history_trap.md`). No acervo antigo era de 0,53–0,54 e 0,44: os
diagnósticos curtos tomaram parte dessas vagas.

O que zera a fração é a política de recuperação `subject`, e não o modelo: ela colapsa
cópias do mesmo texto do mesmo paciente e tira Family History da busca quando a pergunta não
fala de família. A precisão@10 vai a 0,50 no MiniLM@256 e 0,46–0,47 nos braços bge-m3; com a
reescrita ligada, a 0,71 e 0,46–0,49. Nas perguntas sobre a família, a regra mantém Family
History e a precisão fica em 0,50–0,53; tirá-la sempre derrubaria esse número para 0,03–0,10.
A decisão e os números estão em `docs/adr/0004-politica-de-recuperacao-subject.md`.

## Como reproduzir

```bash
cd tcc
./scripts/run_ab.sh                     # as 36 células (sem e com reescrita) e as duas tabelas
./scripts/run_ab.sh bge-m3@8192         # só as 12 células de um braço, e as tabelas
.venv/bin/python scripts/build_ab_table.py eval/ab --out eval/ab/table.md   # só a tabela sem reescrita
.venv/bin/python scripts/build_ab_table.py eval/ab/rewrite --out eval/ab/rewrite/table.md
```

`build_ab_table.py` recusa montar a tabela quando falta célula, quando uma célula aparece
duas vezes, quando as células não saíram dos mesmos parâmetros de busca ou do mesmo estado da
reescrita, ou quando enxergavam seções diferentes no mesmo recorte. Com a reescrita, o
`run_ab.sh` reaproveita as frases de `rewrite/search_queries/gold_sets.json`; apagar o arquivo
faz o LLM reescrever de novo.
