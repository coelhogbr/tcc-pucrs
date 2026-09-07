# Consulta MIMIC

Interface para consultar o conjunto de dados clínicos MIMIC através de um pipeline RAG.
Sem etapa de build, sem `node_modules` — apenas arquivos estáticos e um servidor.

**Trabalho de Conclusão de Curso — Gabriel Coelho.**

## Executar

```bash
./run.sh            # http://localhost:5173
./run.sh 8080       # ou escolha outra porta
```

Abrir o `index.html` diretamente por `file://` também funciona, já que nada é
carregado do sistema de arquivos local por script.

## Arquivos

| Arquivo | Função |
|---|---|
| `index.html` | Layout: barra lateral, aviso, transcrição, campo de envio |
| `assets/styles.css` | Barra de rolagem personalizada, animações, truncamento de linhas |
| `assets/app.js` | Estado, renderização, eventos |
| `assets/rag-client.js` | **O adaptador do backend — o único arquivo a alterar** |
| `assets/mock-data.js` | Sessões e respostas simuladas para a demonstração |

## Conectando o seu RAG

Em `assets/rag-client.js`, edite o bloco `config`:

```js
mode: 'api',
endpoint: 'http://localhost:8000/query',
```

A interface fará um `POST` para esse endpoint:

```json
{ "question": "Resuma as tendências de lactato no choque séptico.",
  "history": [ { "role": "user", "content": "..." } ] }
```

e espera receber:

```json
{
  "text": "Parágrafo de abertura da resposta.",
  "bullets": [ { "label": "Lactato inicial", "text": "Mediana de 3,4 mmol/L…" } ],
  "closing": "Parágrafo de encerramento (opcional).",
  "sources": [
    { "title": "Sumário de Alta — Choque séptico",
      "meta": "MIMIC-IV Note • discharge",
      "url": "#",
      "snippet": "Texto de pré-visualização exibido ao passar o mouse." }
  ]
}
```

Apenas `text` é obrigatório. A função `normalize()` em `rag-client.js` também
aceita uma string simples, ou `answer` / `response` como chave do texto, e monta o
`meta` a partir de `journal` + `type` caso o seu backend envie esses campos.

Seu backend precisa de CORS liberado para a origem da página — por exemplo, no FastAPI:

```python
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173"],
                   allow_methods=["*"], allow_headers=["*"])
```

Também é possível alternar entre os modos em tempo de execução pelo console do
navegador, sem editar arquivos:

```js
RAG.endpoint = 'http://localhost:8000/query';
RAG.mode = 'api';
```

O indicador de status na barra lateral passa de âmbar (Modo Simulado) para verde-azulado
(RAG Conectado) na próxima renderização.

## Atalhos

- `Enter` enviar · `Shift+Enter` nova linha
- `Ctrl/Cmd+K` nova consulta

## Observações

Tailwind, Iconify e Google Fonts são carregados por CDN, então o primeiro
carregamento precisa de acesso à rede; depois disso ficam em cache. Se a
implantação precisar ser totalmente offline, baixe esses três para `assets/` e
troque as tags `<script>`/`<link>` por caminhos relativos.
