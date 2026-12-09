# Validação do MiniLM@256 regerado

Teste de aceitação do ticket `.scratch/embedding-bge-m3/issues/03-recorte-de-1k-e-validacao.md`:
o braço MiniLM@256, importado pelo lote (ticket 02), precisa reproduzir os dois MRRs
publicados antes de o campo legado sair (ADR-0003).

Executado em 2026-09-22, no notebook (CPU), contra o acervo de 8k do Mongo local, com o gold
set `eval/gold_set.json` (12 consultas), `--pool 50` e K = 1, 3, 5, 10. Cada arquivo traz a
procedência completa em `config` (braço, revisão do modelo, gold set, recorte com o hash da
lista de notas, parâmetros da busca), o que a busca enxergava em `searchable` e o veredito
em `reproduction`.

| arquivo | braço | recorte | busca | MRR | publicado | veredito |
|---|---|---|---|---|---|---|
| `legacy_full.json` | legacy | acervo (7 989 notas, 79 178 seções) | ANN, 200 candidatos | 0,8125 | 0,812 | reproduzido |
| `minilm_256_full.json` | MiniLM@256 | acervo (7 989 notas, 79 178 seções) | ANN, 200 candidatos | **0,8542** | 0,812 | **não reproduzido** (+0,0422) |
| `minilm_256_full_nc1000.json` | MiniLM@256 | acervo (7 989 notas, 79 178 seções) | ANN, 1 000 candidatos | 0,8125 | 0,812 | reproduzido |
| `minilm_256_full_exact.json` | MiniLM@256 | acervo (7 989 notas, 79 178 seções) | exata | 0,8125 | 0,812 | reproduzido |
| `minilm_256_first_1000.json` | MiniLM@256 | `first-1000` (999 notas, 10 015 seções) | ANN, 200 candidatos | 0,8819 | 0,882 | reproduzido |
| `minilm_256_first_1000_exact.json` | MiniLM@256 | `first-1000` (999 notas, 10 015 seções) | exata | 0,8819 | 0,882 | reproduzido |

**Decisão (2026-09-23):** o pesquisador aceitou a busca exata como validação do 8k. Os dois
MRRs publicados estão reproduzidos: 0,812 em `minilm_256_full_exact.json` e 0,882 em
`minilm_256_first_1000.json`.

## O recorte de 1k

Reconstruído das primeiras 1 000 linhas de `discharge.csv.gz` (`--first-notes 1000`), pela
mesma leitura que a ingestão usa. Conta linhas, como a ingestão, e não notas distintas, como
diz a spec; no MIMIC cada linha é uma nota distinta, então as duas leituras coincidem. Dá 999
notas e 10 015 seções com vetor — os números exatos da `docs/fase4.html` —, e os ranks por consulta batem com a tabela publicada lá
(q05 no rank 12, q10 no rank 2, as demais no rank 1).

## A divergência no acervo de 8k

Com os parâmetros publicados (ANN, `numCandidates` 200), o MiniLM@256 diverge do legado numa
consulta só:

| consulta | legado (e publicado) | MiniLM@256, ANN | MiniLM@256, exata |
|---|---|---|---|
| q04 | rank 2 (atrás de `10224486-DS-20`) | rank 1 | rank 2 (atrás de `10224486-DS-20`) |

O top-10 da q01 também difere (três notas trocadas abaixo do alvo, que segue no rank 1). As
outras dez consultas dão o mesmo top-10.

**Os vetores não são a causa.** Comparados seção a seção em 3 000 seções, o campo legado e o
do MiniLM@256 têm cosseno ≥ 0,9999999999994 e diferença máxima de 2,2e-7 por componente: o
arredondamento de float64 para float32.

**A causa é a busca aproximada.** Na busca exata os dois braços dão o mesmo MRR, 0,8125, com
os mesmos ranks e o mesmo top-10 em 11 das 12 consultas. Na 12ª (q09), as posições 5 e 6
trocam entre si: duas notas do mesmo paciente com scores empatados na precisão do float32.
Com 200 candidatos, o ANN do índice `vector_minilm_256` não visita `10224486-DS-20`, que é de
fato mais próxima da q04 do que a nota-alvo, e isso *sobe* o alvo para o rank 1. O ANN do
índice legado, com os mesmos 200 candidatos, a visita. A hipótese é que o grafo HNSW dos dois
índices difere (outra ordem de inserção, vetores float32 em vez de float64), e não foi
investigada além disso. Com `--num-candidates 1000`, o ANN do índice novo volta a dar 0,8125
(`minilm_256_full_nc1000.json`). A comparação dos vetores foi feita à mão e não tem arquivo.
No recorte de 1k, ANN e busca exata dão o mesmo top-10 nas 12 consultas.

## Como reproduzir

```bash
cd tcc
HF_HUB_OFFLINE=1 .venv/bin/python scripts/evaluate_retrieval.py --arm MiniLM@256 \
    --expect-mrr 0.812 --out eval/validation/minilm_256_full.json
HF_HUB_OFFLINE=1 .venv/bin/python scripts/evaluate_retrieval.py --arm MiniLM@256 --num-candidates 1000 \
    --expect-mrr 0.812 --out eval/validation/minilm_256_full_nc1000.json
HF_HUB_OFFLINE=1 .venv/bin/python scripts/evaluate_retrieval.py --arm MiniLM@256 --exact \
    --expect-mrr 0.812 --out eval/validation/minilm_256_full_exact.json
HF_HUB_OFFLINE=1 .venv/bin/python scripts/evaluate_retrieval.py --arm legacy \
    --expect-mrr 0.812 --out eval/validation/legacy_full.json
HF_HUB_OFFLINE=1 .venv/bin/python scripts/evaluate_retrieval.py --arm MiniLM@256 --first-notes 1000 \
    --expect-mrr 0.882 --out eval/validation/minilm_256_first_1000.json
HF_HUB_OFFLINE=1 .venv/bin/python scripts/evaluate_retrieval.py --arm MiniLM@256 --first-notes 1000 --exact \
    --expect-mrr 0.882 --out eval/validation/minilm_256_first_1000_exact.json
```

Com `--expect-mrr`, o comando sai com código 1 quando o MRR não reproduz, depois de gravar o
arquivo.
