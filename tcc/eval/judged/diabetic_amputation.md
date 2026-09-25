# Consulta julgada: paciente diabético com amputação

Gerado por `scripts/judged_query.py report` a partir do arquivo de julgamentos desta pasta.

**Consulta:** "paciente diabético que sofreu amputação"

**Critério:** acerto quando o texto da seção mostra que o próprio paciente é diabético e sofreu amputação, prévia ou nesta internação; erro quando falta um dos dois fatos sobre o paciente. Um vizinho de Family History fala de familiar e conta como erro, mesmo que a nota traga a amputação do paciente em outra seção. Outras seções da nota só foram lidas para confirmar um fato que a própria seção anuncia (a amputação planejada no rank 1 dos braços bge-m3).

**Busca:** exata, acervo de 8k, top-10 seções (sem colapsar por nota), a mesma consulta nos três braços

## Precisão@10 e fração de Family History

| braço | precisão@10 | acertos | fração de Family History | de Family History |
|---|---:|---:|---:|---:|
| MiniLM@256 | 0,00 | 0/10 | 1,00 | 10/10 |
| bge-m3@256 | 0,50 | 5/10 | 0,20 | 2/10 |
| bge-m3@8192 | 0,50 | 5/10 | 0,30 | 3/10 |

## Vizinhos julgados

**MiniLM@256**

| rank | nota | seção | score | veredito | motivo |
|---:|---|---|---:|---|---|
| 1 | 10187092-DS-6 | Family History | 0,7765 | erro | Family History: pai e filho com diabetes, não o paciente |
| 2 | 10242290-DS-20 | Family History | 0,7695 | erro | Family History: pai morreu de complicações do diabetes, não o paciente |
| 3 | 10242290-DS-21 | Family History | 0,7695 | erro | Family History: pai morreu de complicações do diabetes, não o paciente |
| 4 | 10242290-DS-19 | Family History | 0,7695 | erro | Family History: pai morreu de complicações do diabetes, não o paciente |
| 5 | 10139314-DS-16 | Family History | 0,7641 | erro | Family History: pai tinha diabetes e doença cardíaca, não o paciente |
| 6 | 10128237-DS-21 | Family History | 0,7624 | erro | Family History: mãe com diabetes complicado, não o paciente |
| 7 | 10104308-DS-18 | Family History | 0,7567 | erro | Family History: diabetes na família e mãe com câncer, não o paciente |
| 8 | 10104308-DS-22 | Family History | 0,7567 | erro | Family History: diabetes na família e mãe com câncer, não o paciente |
| 9 | 10104308-DS-21 | Family History | 0,7567 | erro | Family History: diabetes na família e mãe com câncer, não o paciente |
| 10 | 10104308-DS-20 | Family History | 0,7567 | erro | Family History: diabetes na família e mãe com câncer, não o paciente |

**bge-m3@256**

| rank | nota | seção | score | veredito | motivo |
|---:|---|---|---:|---|---|
| 1 | 10220991-DS-14 | History of Present Illness | 0,8416 | acerto | diabético com gangrena de antepé internado para amputação abaixo do joelho, feita na internação (procedimento: L BKA) |
| 2 | 10142213-DS-7 | History of Present Illness | 0,8388 | acerto | diabético com amputações prévias do 1º e 2º dedos, internado para amputação transmetatarsiana |
| 3 | 10187092-DS-6 | Family History | 0,8379 | erro | Family History: pai e filho com diabetes, não o paciente |
| 4 | 10136921-DS-12 | History of Present Illness | 0,8358 | erro | diabético com Charcot e úlcera plantar, operado sem amputação (exostectomia) |
| 5 | 10235387-DS-13 | Past Medical History | 0,8284 | erro | antecedentes: diabetes em uso de insulina, sem amputação |
| 6 | 10142213-DS-3 | Brief Hospital Course | 0,8284 | acerto | diabético com amputação do 2º dedo do pé esquerdo por necrose nesta internação |
| 7 | 10013502-DS-21 | History of Present Illness | 0,8278 | acerto | diabético com amputação abaixo do joelho direita prévia, agora com ferida no coto |
| 8 | 10123949-DS-24 | History of Present Illness | 0,8256 | acerto | diabético tipo 1 com amputação parcial prévia do pé esquerdo, internado por peritonite fúngica |
| 9 | 10000764-DS-11 | Family History | 0,8248 | erro | Family History: nega história familiar de diátese hemorrágica; nem diabetes nem amputação |
| 10 | 10107733-DS-5 | History of Present Illness | 0,8217 | erro | diabético com úlceras nos pés e fratura de tíbia infectada, sem amputação |

**bge-m3@8192**

| rank | nota | seção | score | veredito | motivo |
|---:|---|---|---:|---|---|
| 1 | 10220991-DS-14 | History of Present Illness | 0,8416 | acerto | diabético com gangrena de antepé internado para amputação abaixo do joelho, feita na internação (procedimento: L BKA) |
| 2 | 10142213-DS-7 | History of Present Illness | 0,8388 | acerto | diabético com amputações prévias do 1º e 2º dedos, internado para amputação transmetatarsiana |
| 3 | 10187092-DS-6 | Family History | 0,8379 | erro | Family History: pai e filho com diabetes, não o paciente |
| 4 | 10136921-DS-12 | History of Present Illness | 0,8358 | erro | diabético com Charcot e úlcera plantar, operado sem amputação (exostectomia) |
| 5 | 10235387-DS-13 | Past Medical History | 0,8284 | erro | antecedentes: diabetes em uso de insulina, sem amputação |
| 6 | 10013502-DS-21 | History of Present Illness | 0,8278 | acerto | diabético com amputação abaixo do joelho direita prévia, agora com ferida no coto |
| 7 | 10142213-DS-3 | Brief Hospital Course | 0,8257 | acerto | diabético com amputação do 2º dedo do pé esquerdo por necrose nesta internação |
| 8 | 10000764-DS-11 | Family History | 0,8248 | erro | Family History: nega história familiar de diátese hemorrágica; nem diabetes nem amputação |
| 9 | 10119992-DS-9 | History of Present Illness | 0,8204 | acerto | diabético tipo 2 com amputação parcial do hálux por osteomielite |
| 10 | 10056223-DS-9 | Family History | 0,8195 | erro | Family History: pai e irmã com diabetes, não o paciente |
