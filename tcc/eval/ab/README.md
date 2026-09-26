# A/B de embeddings: 3 braços × 3 idiomas × 2 recortes

Ticket `.scratch/embedding-bge-m3/issues/07-tabela-do-ab.md`. A tabela consolidada está em
[`table.md`](table.md); esta nota diz como ela foi produzida e o que ela sustenta.

## Como foi produzida

Executado em 2026-09-25, no notebook (CPU, torch 2.9.1+cpu, a mesma versão com que o desktop
gerou os vetores), contra o acervo de 8k do Mongo local, com os vetores dos três braços
gerados na GPU do desktop (manifestos em `../validation/manifests/`).

- **Braços:** MiniLM@256, bge-m3@256 e bge-m3@8192, nas revisões fixadas no registro de braços.
- **Idiomas:** `eval/gold_set.json` (inglês), `eval/gold_set_pt_technical.json` e
  `eval/gold_set_pt_colloquial.json` — as mesmas 12 consultas, com a mesma nota-alvo cada.
- **Recortes:** o acervo de 8k (7 989 notas, 79 178 seções) e o recorte de 1k, como filtro
  de `note_id` dentro do vector search. O recorte lista as notas das 1 000 primeiras linhas do
  discharge (`notes: 1000` no arquivo); 999 delas têm seção com vetor, 10 015 seções
  (`searchable`), como na `fase4`.
- **Busca, igual nas 18 células:** exata, pool de 50 seções colapsadas em notas, K = 1, 3, 5
  e 10. A busca exata foi escolhida porque, com ANN e 200 candidatos, o MiniLM@256 sobre 8k
  não reproduz o MRR publicado por causa do grafo HNSW, não do vetor
  (`../validation/README.md`); com ela, a busca sai do A/B como variável.

Cada célula tem um arquivo `<braço>_<idioma>_<recorte>.json` nesta pasta, com a procedência
completa em `config` (braço, modelo, revisão, janela, campo, índice, gold set, recorte com o
hash da lista de notas, parâmetros da busca), o que a busca enxergava em `searchable` e o rank
e o top-10 de cada consulta em `per_query`. O MiniLM@256 em inglês reproduz os números
publicados: MRR 0,8125 no acervo de 8k e 0,8819 no recorte de 1k (publicados como 0,812 e
0,882).

## O que a tabela sustenta

- **O efeito do modelo existe, e é do idioma.** Na mesma janela de 256 tokens, trocar o
  MiniLM pelo bge-m3 soma 0,376 de MRR em português técnico e 0,417 em português coloquial
  no acervo de 8k (0,313 e 0,391 no recorte de 1k). Em inglês, a soma é de 0,054 (0,014 no
  1k): duas consultas mudam de rank (q04 de 2 para 1; q05 entra no pool, no rank 7).
- **O MiniLM não atende quem pergunta em português coloquial.** No acervo de 8k, 11 das 12
  consultas coloquiais não trazem a nota-alvo entre as notas das 50 seções mais próximas, e
  o MRR é 0,003. Em português técnico, o MRR cai de 0,812 para 0,394.
- **O efeito da janela não aparece neste gold set.** Com o mesmo modelo, passar de 256 para
  8 192 tokens muda o MRR em no máximo 0,021, e toda a diferença de Recall@K cabe numa
  consulta (0,083 = 1/12). A mudança mais visível é a q05 em inglês, do rank 7 para o 4 no
  acervo de 8k.
- **O bge-m3 não fecha a distância entre o coloquial e o técnico.** Mesmo no bge-m3@8192, o
  coloquial fica em 0,421 contra 0,774 do técnico no acervo de 8k. Nos dois braços bge-m3,
  5 das 12 consultas coloquiais (q01, q05, q08, q09 e q10) não trazem a nota-alvo no pool no
  acervo de 8k, e 3 (q05, q08 e q09) no recorte de 1k.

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
- **Generalização para o acervo completo.** Os números são de 8k e de 1k notas, de 331 794.
- **Qualidade de resposta.** A tabela mede a recuperação, não a resposta gerada.

## O que o bge-m3 não resolveu: a armadilha do Family History

O ganho acima é sobre achar a nota-alvo. Ele não diz de quem a seção recuperada fala. Numa
pergunta por uma condição do paciente, o bge-m3 aumentou a fração de seções de *Family
History* no top-10, que falam de um familiar e não respondem a pergunta: 0,53–0,54 nos dois
braços bge-m3 contra 0,44 no MiniLM@256, com precisão@10 de 0,24 contra 0,29. No inglês, o
bge-m3 chegou a 0,60 de Family History. São oito consultas julgadas seção a seção
(`../judged/family_history_trap.md`).

O que reduziu a fração foi a política de recuperação `subject`, e não o modelo. Ela colapsa
cópias do mesmo texto do mesmo paciente e tira Family History da busca quando a pergunta não
fala de família. Com ela, a fração cai a zero nos três braços. A precisão@10 sobe para 0,57
no bge-m3@256, 0,59 no bge-m3@8192 e 0,49 no MiniLM@256: depois da regra, o bge-m3 passa o
MiniLM também aqui. Nas perguntas sobre a família, a regra mantém Family History e a precisão
fica em 0,50–0,53; tirá-la sempre derrubaria esse número para 0,12–0,15. A decisão e os
números estão em `docs/adr/0004-politica-de-recuperacao-subject.md`.

## Como reproduzir

```bash
cd tcc
./scripts/run_ab.sh                     # as 18 células e a tabela
./scripts/run_ab.sh bge-m3@8192         # só as 6 células de um braço, e a tabela
.venv/bin/python scripts/build_ab_table.py eval/ab --out eval/ab/table.md   # só a tabela
```

`build_ab_table.py` recusa montar a tabela quando falta célula, quando uma célula aparece
duas vezes ou quando as células não saíram dos mesmos parâmetros de busca.
