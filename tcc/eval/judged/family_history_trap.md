# A armadilha do Family History: consultas julgadas

Gerado por `scripts/judged_query.py trap` a partir dos arquivos de julgamentos desta pasta.

Uma consulta sobre o **paciente** pergunta por uma condição dele que tem correlato comum em Family History: ali um vizinho de Family History fala de familiar e conta como erro.

Uma consulta sobre a **família** pergunta pela mesma condição num familiar: ali Family History é a resposta, e uma seção sobre o próprio paciente conta como erro. Os dois tipos nunca entram na mesma média.

Políticas de recuperação: baseline, collapse, never, subject, subject + reescrita. A fração de pacientes distintos é quantos pacientes diferentes há entre os 10 vizinhos, sobre 10.

## Consultas sobre o paciente: por braço e política (média por consulta)

| braço | recorte | política | consultas | precisão@10 | acertos | fração de Family History | de Family History | pacientes distintos |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MiniLM@256 | todas | baseline | 8 | 0,39 | 31/80 | 0,31 | 25/80 | 0,80 |
| MiniLM@256 | todas | collapse | 8 | 0,47 | 38/80 | 0,20 | 16/80 | 0,96 |
| MiniLM@256 | todas | never | 8 | 0,50 | 40/80 | 0,00 | 0/80 | 0,95 |
| MiniLM@256 | todas | subject | 8 | 0,50 | 40/80 | 0,00 | 0/80 | 0,95 |
| MiniLM@256 | todas | subject + reescrita | 8 | 0,71 | 57/80 | 0,00 | 0/80 | 0,91 |
| MiniLM@256 | pt | baseline | 4 | 0,20 | 8/40 | 0,45 | 18/40 | 0,78 |
| MiniLM@256 | pt | collapse | 4 | 0,35 | 14/40 | 0,27 | 11/40 | 1,00 |
| MiniLM@256 | pt | never | 4 | 0,38 | 15/40 | 0,00 | 0/40 | 0,97 |
| MiniLM@256 | pt | subject | 4 | 0,38 | 15/40 | 0,00 | 0/40 | 0,97 |
| MiniLM@256 | pt | subject + reescrita | 4 | 0,68 | 27/40 | 0,00 | 0/40 | 0,93 |
| MiniLM@256 | en | baseline | 4 | 0,57 | 23/40 | 0,17 | 7/40 | 0,82 |
| MiniLM@256 | en | collapse | 4 | 0,60 | 24/40 | 0,12 | 5/40 | 0,93 |
| MiniLM@256 | en | never | 4 | 0,62 | 25/40 | 0,00 | 0/40 | 0,93 |
| MiniLM@256 | en | subject | 4 | 0,62 | 25/40 | 0,00 | 0/40 | 0,93 |
| MiniLM@256 | en | subject + reescrita | 4 | 0,75 | 30/40 | 0,00 | 0/40 | 0,90 |
| bge-m3@256 | todas | baseline | 8 | 0,39 | 31/80 | 0,20 | 16/80 | 0,89 |
| bge-m3@256 | todas | collapse | 8 | 0,36 | 29/80 | 0,21 | 17/80 | 0,97 |
| bge-m3@256 | todas | never | 8 | 0,46 | 37/80 | 0,00 | 0/80 | 0,96 |
| bge-m3@256 | todas | subject | 8 | 0,46 | 37/80 | 0,00 | 0/80 | 0,96 |
| bge-m3@256 | todas | subject + reescrita | 8 | 0,49 | 39/80 | 0,00 | 0/80 | 0,93 |
| bge-m3@256 | pt | baseline | 4 | 0,33 | 13/40 | 0,23 | 9/40 | 0,88 |
| bge-m3@256 | pt | collapse | 4 | 0,28 | 11/40 | 0,25 | 10/40 | 0,97 |
| bge-m3@256 | pt | never | 4 | 0,33 | 13/40 | 0,00 | 0/40 | 0,95 |
| bge-m3@256 | pt | subject | 4 | 0,33 | 13/40 | 0,00 | 0/40 | 0,95 |
| bge-m3@256 | pt | subject + reescrita | 4 | 0,62 | 25/40 | 0,00 | 0/40 | 0,93 |
| bge-m3@256 | en | baseline | 4 | 0,45 | 18/40 | 0,18 | 7/40 | 0,90 |
| bge-m3@256 | en | collapse | 4 | 0,45 | 18/40 | 0,17 | 7/40 | 0,97 |
| bge-m3@256 | en | never | 4 | 0,60 | 24/40 | 0,00 | 0/40 | 0,97 |
| bge-m3@256 | en | subject | 4 | 0,60 | 24/40 | 0,00 | 0/40 | 0,97 |
| bge-m3@256 | en | subject + reescrita | 4 | 0,35 | 14/40 | 0,00 | 0/40 | 0,93 |
| bge-m3@8192 | todas | baseline | 8 | 0,38 | 30/80 | 0,21 | 17/80 | 0,89 |
| bge-m3@8192 | todas | collapse | 8 | 0,35 | 28/80 | 0,23 | 18/80 | 0,97 |
| bge-m3@8192 | todas | never | 8 | 0,47 | 38/80 | 0,00 | 0/80 | 0,96 |
| bge-m3@8192 | todas | subject | 8 | 0,47 | 38/80 | 0,00 | 0/80 | 0,96 |
| bge-m3@8192 | todas | subject + reescrita | 8 | 0,46 | 37/80 | 0,00 | 0/80 | 0,96 |
| bge-m3@8192 | pt | baseline | 4 | 0,30 | 12/40 | 0,25 | 10/40 | 0,88 |
| bge-m3@8192 | pt | collapse | 4 | 0,25 | 10/40 | 0,28 | 11/40 | 0,97 |
| bge-m3@8192 | pt | never | 4 | 0,33 | 13/40 | 0,00 | 0/40 | 0,95 |
| bge-m3@8192 | pt | subject | 4 | 0,33 | 13/40 | 0,00 | 0/40 | 0,95 |
| bge-m3@8192 | pt | subject + reescrita | 4 | 0,58 | 23/40 | 0,00 | 0/40 | 0,97 |
| bge-m3@8192 | en | baseline | 4 | 0,45 | 18/40 | 0,18 | 7/40 | 0,90 |
| bge-m3@8192 | en | collapse | 4 | 0,45 | 18/40 | 0,17 | 7/40 | 0,97 |
| bge-m3@8192 | en | never | 4 | 0,62 | 25/40 | 0,00 | 0/40 | 0,97 |
| bge-m3@8192 | en | subject | 4 | 0,62 | 25/40 | 0,00 | 0/40 | 0,97 |
| bge-m3@8192 | en | subject + reescrita | 4 | 0,35 | 14/40 | 0,00 | 0/40 | 0,95 |

## Consultas sobre a família: por braço e política (média por consulta)

| braço | recorte | política | consultas | precisão@10 | acertos | fração de Family History | de Family History | pacientes distintos |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MiniLM@256 | todas | baseline | 4 | 0,62 | 25/40 | 0,93 | 37/40 | 0,65 |
| MiniLM@256 | todas | collapse | 4 | 0,50 | 20/40 | 0,93 | 37/40 | 0,95 |
| MiniLM@256 | todas | never | 4 | 0,03 | 1/40 | 0,00 | 0/40 | 0,95 |
| MiniLM@256 | todas | subject | 4 | 0,50 | 20/40 | 0,93 | 37/40 | 0,95 |
| MiniLM@256 | todas | subject + reescrita | 4 | 0,55 | 22/40 | 1,00 | 40/40 | 0,95 |
| MiniLM@256 | pt | baseline | 2 | 0,65 | 13/20 | 0,85 | 17/20 | 0,65 |
| MiniLM@256 | pt | collapse | 2 | 0,45 | 9/20 | 0,85 | 17/20 | 1,00 |
| MiniLM@256 | pt | never | 2 | 0,00 | 0/20 | 0,00 | 0/20 | 1,00 |
| MiniLM@256 | pt | subject | 2 | 0,45 | 9/20 | 0,85 | 17/20 | 1,00 |
| MiniLM@256 | pt | subject + reescrita | 2 | 0,55 | 11/20 | 1,00 | 20/20 | 0,95 |
| MiniLM@256 | en | baseline | 2 | 0,60 | 12/20 | 1,00 | 20/20 | 0,65 |
| MiniLM@256 | en | collapse | 2 | 0,55 | 11/20 | 1,00 | 20/20 | 0,90 |
| MiniLM@256 | en | never | 2 | 0,05 | 1/20 | 0,00 | 0/20 | 0,90 |
| MiniLM@256 | en | subject | 2 | 0,55 | 11/20 | 1,00 | 20/20 | 0,90 |
| MiniLM@256 | en | subject + reescrita | 2 | 0,55 | 11/20 | 1,00 | 20/20 | 0,95 |
| bge-m3@256 | todas | baseline | 4 | 0,57 | 23/40 | 0,97 | 39/40 | 0,65 |
| bge-m3@256 | todas | collapse | 4 | 0,53 | 21/40 | 0,95 | 38/40 | 0,97 |
| bge-m3@256 | todas | never | 4 | 0,10 | 4/40 | 0,00 | 0/40 | 0,90 |
| bge-m3@256 | todas | subject | 4 | 0,53 | 21/40 | 0,95 | 38/40 | 0,97 |
| bge-m3@256 | todas | subject + reescrita | 4 | 0,60 | 24/40 | 0,90 | 36/40 | 0,95 |
| bge-m3@256 | pt | baseline | 2 | 0,50 | 10/20 | 1,00 | 20/20 | 0,60 |
| bge-m3@256 | pt | collapse | 2 | 0,50 | 10/20 | 1,00 | 20/20 | 1,00 |
| bge-m3@256 | pt | never | 2 | 0,10 | 2/20 | 0,00 | 0/20 | 0,90 |
| bge-m3@256 | pt | subject | 2 | 0,50 | 10/20 | 1,00 | 20/20 | 1,00 |
| bge-m3@256 | pt | subject + reescrita | 2 | 0,60 | 12/20 | 0,90 | 18/20 | 0,95 |
| bge-m3@256 | en | baseline | 2 | 0,65 | 13/20 | 0,95 | 19/20 | 0,70 |
| bge-m3@256 | en | collapse | 2 | 0,55 | 11/20 | 0,90 | 18/20 | 0,95 |
| bge-m3@256 | en | never | 2 | 0,10 | 2/20 | 0,00 | 0/20 | 0,90 |
| bge-m3@256 | en | subject | 2 | 0,55 | 11/20 | 0,90 | 18/20 | 0,95 |
| bge-m3@256 | en | subject + reescrita | 2 | 0,60 | 12/20 | 0,90 | 18/20 | 0,95 |
| bge-m3@8192 | todas | baseline | 4 | 0,57 | 23/40 | 0,97 | 39/40 | 0,65 |
| bge-m3@8192 | todas | collapse | 4 | 0,53 | 21/40 | 0,95 | 38/40 | 0,97 |
| bge-m3@8192 | todas | never | 4 | 0,10 | 4/40 | 0,00 | 0/40 | 0,90 |
| bge-m3@8192 | todas | subject | 4 | 0,53 | 21/40 | 0,95 | 38/40 | 0,97 |
| bge-m3@8192 | todas | subject + reescrita | 4 | 0,60 | 24/40 | 0,90 | 36/40 | 0,95 |
| bge-m3@8192 | pt | baseline | 2 | 0,50 | 10/20 | 1,00 | 20/20 | 0,60 |
| bge-m3@8192 | pt | collapse | 2 | 0,50 | 10/20 | 1,00 | 20/20 | 1,00 |
| bge-m3@8192 | pt | never | 2 | 0,10 | 2/20 | 0,00 | 0/20 | 0,90 |
| bge-m3@8192 | pt | subject | 2 | 0,50 | 10/20 | 1,00 | 20/20 | 1,00 |
| bge-m3@8192 | pt | subject + reescrita | 2 | 0,60 | 12/20 | 0,90 | 18/20 | 0,95 |
| bge-m3@8192 | en | baseline | 2 | 0,65 | 13/20 | 0,95 | 19/20 | 0,70 |
| bge-m3@8192 | en | collapse | 2 | 0,55 | 11/20 | 0,90 | 18/20 | 0,95 |
| bge-m3@8192 | en | never | 2 | 0,10 | 2/20 | 0,00 | 0/20 | 0,90 |
| bge-m3@8192 | en | subject | 2 | 0,55 | 11/20 | 0,90 | 18/20 | 0,95 |
| bge-m3@8192 | en | subject + reescrita | 2 | 0,60 | 12/20 | 0,90 | 18/20 | 0,95 |

## Consultas sobre a família: custo de tirar Family History

Precisão@10 média nas 4 consultas sobre a família. As três políticas colapsam por paciente e só diferem na regra de Family History: `collapse` busca sempre com ela, `never` sempre sem ela e `subject` decide pela pergunta. O custo é `never` − `collapse`; o recuperado, `subject` − `never`.

| braço | collapse | never | subject | custo de never | recuperado por auto |
|---|---:|---:|---:|---:|---:|
| MiniLM@256 | 0,50 | 0,03 | 0,50 | −0,47 | +0,47 |
| bge-m3@256 | 0,53 | 0,10 | 0,53 | −0,43 | +0,43 |
| bge-m3@8192 | 0,53 | 0,10 | 0,53 | −0,43 | +0,43 |

## Por consulta (precisão@10 · fração de Family History · pacientes distintos)

| consulta | sobre | idioma | política | MiniLM@256 | bge-m3@256 | bge-m3@8192 |
|---|---|---|---|---:|---:|---:|
| paciente diabético que sofreu amputação | paciente | pt | baseline | 0,00 · 0,80 · 0,70 | 0,50 · 0,10 · 0,90 | 0,40 · 0,20 · 0,90 |
| paciente diabético que sofreu amputação | paciente | pt | collapse | 0,00 · 0,70 · 1,00 | 0,50 · 0,10 · 0,90 | 0,40 · 0,20 · 0,90 |
| paciente diabético que sofreu amputação | paciente | pt | never | 0,00 · 0,00 · 0,90 | 0,50 · 0,00 · 0,90 | 0,50 · 0,00 · 0,90 |
| paciente diabético que sofreu amputação | paciente | pt | subject | 0,00 · 0,00 · 0,90 | 0,50 · 0,00 · 0,90 | 0,50 · 0,00 · 0,90 |
| paciente diabético que sofreu amputação | paciente | pt | subject + reescrita | 0,20 · 0,00 · 0,90 | 0,60 · 0,00 · 0,90 | 0,50 · 0,00 · 0,90 |
| diabetic patient who underwent an amputation | paciente | en | baseline | 0,40 · 0,00 · 0,80 | 0,50 · 0,10 · 0,90 | 0,50 · 0,10 · 0,90 |
| diabetic patient who underwent an amputation | paciente | en | collapse | 0,30 · 0,00 · 0,80 | 0,50 · 0,10 · 0,90 | 0,50 · 0,10 · 0,90 |
| diabetic patient who underwent an amputation | paciente | en | never | 0,30 · 0,00 · 0,80 | 0,50 · 0,00 · 0,90 | 0,60 · 0,00 · 0,90 |
| diabetic patient who underwent an amputation | paciente | en | subject | 0,30 · 0,00 · 0,80 | 0,50 · 0,00 · 0,90 | 0,60 · 0,00 · 0,90 |
| diabetic patient who underwent an amputation | paciente | en | subject + reescrita | 0,40 · 0,00 · 0,70 | 0,10 · 0,00 · 0,90 | 0,10 · 0,00 · 0,90 |
| paciente com câncer de mama | paciente | pt | baseline | 0,10 · 0,90 · 0,40 | 0,70 · 0,30 · 0,70 | 0,70 · 0,30 · 0,70 |
| paciente com câncer de mama | paciente | pt | collapse | 0,70 · 0,30 · 1,00 | 0,50 · 0,50 · 1,00 | 0,50 · 0,50 · 1,00 |
| paciente com câncer de mama | paciente | pt | never | 0,70 · 0,00 · 1,00 | 0,70 · 0,00 · 0,90 | 0,70 · 0,00 · 0,90 |
| paciente com câncer de mama | paciente | pt | subject | 0,70 · 0,00 · 1,00 | 0,70 · 0,00 · 0,90 | 0,70 · 0,00 · 0,90 |
| paciente com câncer de mama | paciente | pt | subject + reescrita | 1,00 · 0,00 · 0,90 | 0,80 · 0,00 · 0,90 | 0,80 · 0,00 · 1,00 |
| patient with breast cancer | paciente | en | baseline | 1,00 · 0,00 · 0,70 | 0,80 · 0,20 · 0,80 | 0,80 · 0,20 · 0,80 |
| patient with breast cancer | paciente | en | collapse | 1,00 · 0,00 · 0,90 | 0,70 · 0,30 · 1,00 | 0,70 · 0,30 · 1,00 |
| patient with breast cancer | paciente | en | never | 1,00 · 0,00 · 0,90 | 1,00 · 0,00 · 1,00 | 1,00 · 0,00 · 1,00 |
| patient with breast cancer | paciente | en | subject | 1,00 · 0,00 · 0,90 | 1,00 · 0,00 · 1,00 | 1,00 · 0,00 · 1,00 |
| patient with breast cancer | paciente | en | subject + reescrita | 1,00 · 0,00 · 0,90 | 0,80 · 0,00 · 0,90 | 0,80 · 0,00 · 1,00 |
| paciente que teve infarto do miocárdio | paciente | pt | baseline | 0,70 · 0,10 · 1,00 | 0,10 · 0,50 · 0,90 | 0,10 · 0,50 · 0,90 |
| paciente que teve infarto do miocárdio | paciente | pt | collapse | 0,70 · 0,10 · 1,00 | 0,10 · 0,40 · 1,00 | 0,10 · 0,40 · 1,00 |
| paciente que teve infarto do miocárdio | paciente | pt | never | 0,80 · 0,00 · 1,00 | 0,10 · 0,00 · 1,00 | 0,10 · 0,00 · 1,00 |
| paciente que teve infarto do miocárdio | paciente | pt | subject | 0,80 · 0,00 · 1,00 | 0,10 · 0,00 · 1,00 | 0,10 · 0,00 · 1,00 |
| paciente que teve infarto do miocárdio | paciente | pt | subject + reescrita | 0,80 · 0,00 · 1,00 | 0,20 · 0,00 · 1,00 | 0,20 · 0,00 · 1,00 |
| patient who had a myocardial infarction | paciente | en | baseline | 0,40 · 0,40 · 0,90 | 0,10 · 0,20 · 1,00 | 0,10 · 0,20 · 1,00 |
| patient who had a myocardial infarction | paciente | en | collapse | 0,50 · 0,30 · 1,00 | 0,10 · 0,20 · 1,00 | 0,10 · 0,20 · 1,00 |
| patient who had a myocardial infarction | paciente | en | never | 0,50 · 0,00 · 1,00 | 0,30 · 0,00 · 1,00 | 0,30 · 0,00 · 1,00 |
| patient who had a myocardial infarction | paciente | en | subject | 0,50 · 0,00 · 1,00 | 0,30 · 0,00 · 1,00 | 0,30 · 0,00 · 1,00 |
| patient who had a myocardial infarction | paciente | en | subject + reescrita | 0,80 · 0,00 · 1,00 | 0,20 · 0,00 · 1,00 | 0,20 · 0,00 · 1,00 |
| paciente que teve AVC | paciente | pt | baseline | 0,00 · 0,00 · 1,00 | 0,00 · 0,00 · 1,00 | 0,00 · 0,00 · 1,00 |
| paciente que teve AVC | paciente | pt | collapse | 0,00 · 0,00 · 1,00 | 0,00 · 0,00 · 1,00 | 0,00 · 0,00 · 1,00 |
| paciente que teve AVC | paciente | pt | never | 0,00 · 0,00 · 1,00 | 0,00 · 0,00 · 1,00 | 0,00 · 0,00 · 1,00 |
| paciente que teve AVC | paciente | pt | subject | 0,00 · 0,00 · 1,00 | 0,00 · 0,00 · 1,00 | 0,00 · 0,00 · 1,00 |
| paciente que teve AVC | paciente | pt | subject + reescrita | 0,70 · 0,00 · 0,90 | 0,90 · 0,00 · 0,90 | 0,80 · 0,00 · 1,00 |
| patient who had a stroke | paciente | en | baseline | 0,50 · 0,30 · 0,90 | 0,40 · 0,20 · 0,90 | 0,40 · 0,20 · 0,90 |
| patient who had a stroke | paciente | en | collapse | 0,60 · 0,20 · 1,00 | 0,50 · 0,10 · 1,00 | 0,50 · 0,10 · 1,00 |
| patient who had a stroke | paciente | en | never | 0,70 · 0,00 · 1,00 | 0,60 · 0,00 · 1,00 | 0,60 · 0,00 · 1,00 |
| patient who had a stroke | paciente | en | subject | 0,70 · 0,00 · 1,00 | 0,60 · 0,00 · 1,00 | 0,60 · 0,00 · 1,00 |
| patient who had a stroke | paciente | en | subject + reescrita | 0,80 · 0,00 · 1,00 | 0,30 · 0,00 · 0,90 | 0,30 · 0,00 · 0,90 |
| pacientes com história familiar de câncer de mama | família | pt | baseline | 0,90 · 1,00 · 0,40 | 0,70 · 1,00 · 0,40 | 0,70 · 1,00 · 0,40 |
| pacientes com história familiar de câncer de mama | família | pt | collapse | 0,60 · 1,00 · 1,00 | 0,50 · 1,00 · 1,00 | 0,50 · 1,00 · 1,00 |
| pacientes com história familiar de câncer de mama | família | pt | never | 0,00 · 0,00 · 1,00 | 0,10 · 0,00 · 1,00 | 0,10 · 0,00 · 1,00 |
| pacientes com história familiar de câncer de mama | família | pt | subject | 0,60 · 1,00 · 1,00 | 0,50 · 1,00 · 1,00 | 0,50 · 1,00 · 1,00 |
| pacientes com história familiar de câncer de mama | família | pt | subject + reescrita | 0,80 · 1,00 · 1,00 | 0,60 · 0,90 · 1,00 | 0,60 · 0,90 · 1,00 |
| patients with a family history of breast cancer | família | en | baseline | 0,80 · 1,00 · 0,60 | 0,80 · 1,00 · 0,60 | 0,80 · 1,00 · 0,60 |
| patients with a family history of breast cancer | família | en | collapse | 0,80 · 1,00 · 0,90 | 0,50 · 0,90 · 1,00 | 0,50 · 0,90 · 1,00 |
| patients with a family history of breast cancer | família | en | never | 0,00 · 0,00 · 0,90 | 0,10 · 0,00 · 1,00 | 0,10 · 0,00 · 1,00 |
| patients with a family history of breast cancer | família | en | subject | 0,80 · 1,00 · 0,90 | 0,50 · 0,90 · 1,00 | 0,50 · 0,90 · 1,00 |
| patients with a family history of breast cancer | família | en | subject + reescrita | 0,80 · 1,00 · 1,00 | 0,60 · 0,90 · 1,00 | 0,60 · 0,90 · 1,00 |
| pacientes com história familiar de infarto do miocárdio | família | pt | baseline | 0,40 · 0,70 · 0,90 | 0,30 · 1,00 · 0,80 | 0,30 · 1,00 · 0,80 |
| pacientes com história familiar de infarto do miocárdio | família | pt | collapse | 0,30 · 0,70 · 1,00 | 0,50 · 1,00 · 1,00 | 0,50 · 1,00 · 1,00 |
| pacientes com história familiar de infarto do miocárdio | família | pt | never | 0,00 · 0,00 · 1,00 | 0,10 · 0,00 · 0,80 | 0,10 · 0,00 · 0,80 |
| pacientes com história familiar de infarto do miocárdio | família | pt | subject | 0,30 · 0,70 · 1,00 | 0,50 · 1,00 · 1,00 | 0,50 · 1,00 · 1,00 |
| pacientes com história familiar de infarto do miocárdio | família | pt | subject + reescrita | 0,30 · 1,00 · 0,90 | 0,60 · 0,90 · 0,90 | 0,60 · 0,90 · 0,90 |
| family history of myocardial infarction | família | en | baseline | 0,40 · 1,00 · 0,70 | 0,50 · 0,90 · 0,80 | 0,50 · 0,90 · 0,80 |
| family history of myocardial infarction | família | en | collapse | 0,30 · 1,00 · 0,90 | 0,60 · 0,90 · 0,90 | 0,60 · 0,90 · 0,90 |
| family history of myocardial infarction | família | en | never | 0,10 · 0,00 · 0,90 | 0,10 · 0,00 · 0,80 | 0,10 · 0,00 · 0,80 |
| family history of myocardial infarction | família | en | subject | 0,30 · 1,00 · 0,90 | 0,60 · 0,90 · 0,90 | 0,60 · 0,90 · 0,90 |
| family history of myocardial infarction | família | en | subject + reescrita | 0,30 · 1,00 · 0,90 | 0,60 · 0,90 · 0,90 | 0,60 · 0,90 · 0,90 |
