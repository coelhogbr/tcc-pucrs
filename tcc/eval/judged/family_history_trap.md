# A armadilha do Family History: consultas julgadas

Gerado por `scripts/judged_query.py trap` a partir dos arquivos de julgamentos desta pasta.

Cada consulta pergunta por uma condição do **paciente** que tem correlato comum em Family History. Um vizinho de Family History fala de familiar e conta como erro.

Políticas de recuperação: baseline, collapse. A fração de pacientes distintos é quantos pacientes diferentes há entre os 10 vizinhos, sobre 10.

## Por braço e política (média por consulta)

| braço | recorte | política | consultas | precisão@10 | acertos | fração de Family History | de Family History | pacientes distintos |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MiniLM@256 | todas | baseline | 8 | 0,29 | 23/80 | 0,44 | 35/80 | 0,75 |
| MiniLM@256 | todas | collapse | 8 | 0,34 | 27/80 | 0,34 | 27/80 | 0,97 |
| MiniLM@256 | pt | baseline | 4 | 0,17 | 7/40 | 0,53 | 21/40 | 0,72 |
| MiniLM@256 | pt | collapse | 4 | 0,17 | 7/40 | 0,48 | 19/40 | 1,00 |
| MiniLM@256 | en | baseline | 4 | 0,40 | 16/40 | 0,35 | 14/40 | 0,78 |
| MiniLM@256 | en | collapse | 4 | 0,50 | 20/40 | 0,20 | 8/40 | 0,95 |
| bge-m3@256 | todas | baseline | 8 | 0,24 | 19/80 | 0,54 | 43/80 | 0,80 |
| bge-m3@256 | todas | collapse | 8 | 0,30 | 24/80 | 0,44 | 35/80 | 0,93 |
| bge-m3@256 | pt | baseline | 4 | 0,17 | 7/40 | 0,47 | 19/40 | 0,85 |
| bge-m3@256 | pt | collapse | 4 | 0,23 | 9/40 | 0,40 | 16/40 | 0,95 |
| bge-m3@256 | en | baseline | 4 | 0,30 | 12/40 | 0,60 | 24/40 | 0,75 |
| bge-m3@256 | en | collapse | 4 | 0,38 | 15/40 | 0,47 | 19/40 | 0,90 |
| bge-m3@8192 | todas | baseline | 8 | 0,24 | 19/80 | 0,53 | 42/80 | 0,81 |
| bge-m3@8192 | todas | collapse | 8 | 0,29 | 23/80 | 0,46 | 37/80 | 0,91 |
| bge-m3@8192 | pt | baseline | 4 | 0,17 | 7/40 | 0,45 | 18/40 | 0,88 |
| bge-m3@8192 | pt | collapse | 4 | 0,23 | 9/40 | 0,40 | 16/40 | 0,95 |
| bge-m3@8192 | en | baseline | 4 | 0,30 | 12/40 | 0,60 | 24/40 | 0,75 |
| bge-m3@8192 | en | collapse | 4 | 0,35 | 14/40 | 0,53 | 21/40 | 0,88 |

## Por consulta (precisão@10 · fração de Family History · pacientes distintos)

| consulta | idioma | política | MiniLM@256 | bge-m3@256 | bge-m3@8192 |
|---|---|---|---:|---:|---:|
| paciente diabético que sofreu amputação | pt | baseline | 0,00 · 1,00 · 0,50 | 0,50 · 0,20 · 0,90 | 0,50 · 0,30 · 0,90 |
| paciente diabético que sofreu amputação | pt | collapse | 0,00 · 0,80 · 1,00 | 0,50 · 0,20 · 0,90 | 0,50 · 0,30 · 0,90 |
| diabetic patient who underwent an amputation | en | baseline | 0,40 · 0,00 · 0,80 | 0,60 · 0,10 · 0,90 | 0,60 · 0,10 · 0,90 |
| diabetic patient who underwent an amputation | en | collapse | 0,30 · 0,00 · 0,80 | 0,60 · 0,10 · 0,90 | 0,60 · 0,10 · 0,90 |
| paciente com câncer de mama | pt | baseline | 0,00 · 1,00 · 0,40 | 0,00 · 1,00 · 0,70 | 0,00 · 1,00 · 0,70 |
| paciente com câncer de mama | pt | collapse | 0,00 · 1,00 · 1,00 | 0,20 · 0,80 · 0,90 | 0,20 · 0,80 · 0,90 |
| patient with breast cancer | en | baseline | 0,30 · 0,70 · 0,50 | 0,40 · 0,60 · 0,90 | 0,40 · 0,60 · 0,90 |
| patient with breast cancer | en | collapse | 0,70 · 0,30 · 1,00 | 0,50 · 0,50 · 0,90 | 0,40 · 0,60 · 0,90 |
| paciente que teve infarto do miocárdio | pt | baseline | 0,70 · 0,10 · 1,00 | 0,10 · 0,70 · 0,80 | 0,20 · 0,50 · 0,90 |
| paciente que teve infarto do miocárdio | pt | collapse | 0,70 · 0,10 · 1,00 | 0,10 · 0,60 · 1,00 | 0,20 · 0,50 · 1,00 |
| patient who had a myocardial infarction | en | baseline | 0,40 · 0,40 · 0,90 | 0,10 · 0,80 · 0,80 | 0,10 · 0,80 · 0,80 |
| patient who had a myocardial infarction | en | collapse | 0,50 · 0,30 · 1,00 | 0,20 · 0,70 · 1,00 | 0,20 · 0,70 · 1,00 |
| paciente que teve AVC | pt | baseline | 0,00 · 0,00 · 1,00 | 0,10 · 0,00 · 1,00 | 0,00 · 0,00 · 1,00 |
| paciente que teve AVC | pt | collapse | 0,00 · 0,00 · 1,00 | 0,10 · 0,00 · 1,00 | 0,00 · 0,00 · 1,00 |
| patient who had a stroke | en | baseline | 0,50 · 0,30 · 0,90 | 0,10 · 0,90 · 0,40 | 0,10 · 0,90 · 0,40 |
| patient who had a stroke | en | collapse | 0,50 · 0,20 · 1,00 | 0,20 · 0,60 · 0,80 | 0,20 · 0,70 · 0,70 |
