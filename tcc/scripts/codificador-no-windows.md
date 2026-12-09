# Codificador do lote no Windows, passo a passo

Gera os vetores dos braços MiniLM@256, bge-m3@256 e bge-m3@8192 na RTX 5070 do
desktop, a partir do `sections.jsonl` exportado no notebook. Não precisa de
Python, WSL, Docker nem do repositório: o `uv` monta um ambiente isolado com o
Python e o torch certos, e nada disso se instala no sistema do Windows.

**O `sections.jsonl` leva texto do MIMIC** (ADR-0003). Ele fica só no pendrive e
na pasta de trabalho, e é apagado dos dois no passo 9.

No pendrive, preparado no notebook: `encode_batch.py` e este guia (de `tcc/scripts/`)
e `sections.jsonl` (de `scripts/export_batch.py`).

Todos os comandos rodam no **PowerShell** (menu Iniciar → "PowerShell").

## 1. Instalar o uv

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Feche o PowerShell e abra de novo, para o `uv` entrar no PATH. Confira:

```powershell
uv --version
```

## 2. Conferir o driver da GPU

```powershell
nvidia-smi
```

A tabela precisa mostrar a **RTX 5070** e, no canto superior direito,
**CUDA Version 12.8 ou maior**. Se o comando não existir ou a versão for menor,
atualize o driver pelo NVIDIA App (ou em nvidia.com/drivers) e reinicie.

## 3. Impedir que o PC durma

Configurações → Sistema → Energia → "Quando conectado, colocar o dispositivo em
suspensão após": **Nunca**. A execução retoma depois de uma interrupção, mas
dormir no meio da noite custa a noite.

## 4. Copiar o lote para o desktop

Crie uma pasta de trabalho e copie do pendrive o codificador e a entrada
(troque `E:` pela letra do pendrive):

```powershell
mkdir C:\lote
cd C:\lote
copy E:\encode_batch.py .
copy E:\sections.jsonl .
```

## 5. Benchmark

```powershell
uv run encode_batch.py sections.jsonl --benchmark
```

Na primeira vez, o `uv` baixa o Python 3.12, o torch para CUDA 12.8 (cerca de
3 GB) e as bibliotecas; o codificador baixa os modelos (o bge-m3 tem 2,3 GB).
Isso só acontece uma vez.

A saída começa com a versão do torch — tem de dizer `CUDA 12.8` — e o nome da
GPU. Se aparecer "O torch não enxerga CUDA", volte ao passo 2: o codificador
não começa sem GPU.

Para cada braço, o benchmark embeda 200 seções espalhadas pelo arquivo e
imprime seções por segundo e uma estimativa da execução inteira. Anote as três
linhas `[OK]` no ticket 05. Nada é gravado.

## 6. Execução inteira

```powershell
uv run encode_batch.py sections.jsonl --out vetores
```

Uma barra por braço mostra o progresso e o tempo restante. A barra conta
tokens, e as seções vão da mais longa para a mais curta: no começo a
estimativa é pessimista e vai encurtando.

- **Só alguns braços:** `--arms bge-m3@8192` (ou vários, separados por espaço).
- **Aviso de falta de memória** (`[!] ... orçamento do lote cai para ...`): é o
  recuo automático, não um erro. A execução segue com lotes menores.
- **Se parar** (Ctrl+C, queda de energia, reinício do Windows): rode **o mesmo
  comando** de novo. Cada braço retoma do último checkpoint, e um braço que já
  terminou não é refeito. O resultado é o mesmo de uma execução sem parada.
- **Refazer um braço já terminado:** apague a pasta dele em `vetores\` e rode
  de novo.

Ao fim, cada braço tem a sua pasta:

```
vetores\MiniLM@256\    vectors.npy  ids.json  manifest.json
vetores\bge-m3@256\    vectors.npy  ids.json  manifest.json
vetores\bge-m3@8192\   vectors.npy  ids.json  manifest.json
```

Nenhum desses arquivos tem texto clínico: só números, identificadores e o
manifesto (braço, modelo, GPU, versões, horários).

## 7. Levar os vetores de volta

```powershell
xcopy /E /I vetores E:\vetores
```

## 8. Importar no notebook

Fora deste passo a passo: no notebook, `scripts/import_batch.py` e
`scripts/create_vector_index.py` para cada braço (ticket 05). Confirme que as
três importações passaram antes de seguir.

## 9. Apagar o arquivo de entrada do desktop e do pendrive

Com os vetores importados, apague o `sections.jsonl` dos dois lugares.
`Remove-Item` apaga sem passar pela Lixeira:

```powershell
Remove-Item C:\lote\sections.jsonl
Remove-Item E:\sections.jsonl
```

Confira que sumiu dos dois (`dir C:\lote`, `dir E:\`) e anote a data no
ticket 05. Os vetores, o codificador e o ambiente do `uv` podem ficar: não
guardam texto do MIMIC.
