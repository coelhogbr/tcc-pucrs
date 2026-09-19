/**
 * rag-client.js — o ÚNICO arquivo que você precisa alterar para sair do modo
 * simulado e usar o RAG real.
 *
 * A interface nunca conversa diretamente com o backend; ela chama `RAG.ask()` e
 * renderiza o que voltar. Mude `RAG.mode` para 'api' e aponte `RAG.endpoint` para
 * o seu serviço para fazer a troca.
 *
 * Resposta esperada do backend (JSON):
 * {
 *   "text":    "Parágrafo de abertura da resposta.",
 *   "bullets": [ { "label": "Achado", "text": "Detalhe." } ],
 *   "closing": "Parágrafo de encerramento (opcional).",
 *   "incomplete": false,
 *   "sources": [ { "title": "...", "meta": "Periódico • Tipo de fonte",
 *                  "url": "https://...", "snippet": "..." } ],
 *   "neighbors": [ { "note_id": "...", "section": "...", "score": 0.91,
 *                    "text": "trecho inteiro", "used": true } ]
 * }
 *
 * Apenas `text` é obrigatório. `bullets`, `closing`, `incomplete`, `sources` e
 * `neighbors` podem ser omitidos. `incomplete: true` diz que a geração bateu no
 * teto de tokens e a resposta está pela metade — a interface avisa antes do texto.
 * `neighbors` são todos os candidatos que a busca vetorial devolveu, e `used` diz
 * quais entraram no contexto enviado ao modelo; `sources` continua sendo só o
 * contexto, e os vizinhos são o superconjunto que inclui os descartados. O trecho
 * vem inteiro, porque a expansão no painel não chama o backend de novo.
 * Se o seu backend devolver uma string simples, `normalize()` também dá conta.
 *
 * Em falha, o backend responde com código de erro e o mesmo formato acrescido de
 * `stage` ('retrieval' ou 'generation') e `error`. `ask()` levanta um Error com
 * essas duas informações e com as `sources` e os `neighbors` que a recuperação
 * tinha encontrado — uma falha na geração não apaga o resultado da recuperação.
 */
window.RAG = (function () {
  'use strict';

  const config = {
    /** 'mock' = respostas prontas de mock-data.js. 'api' = POST para `endpoint`. */
    mode: 'api',

    /** Seu serviço RAG. Ajuste host/porta/caminho conforme o seu backend. */
    endpoint: 'http://localhost:8000/query',

    /** Latência simulada no modo mock, em ms. */
    mockLatency: [700, 1400],

    /** Caracteres por ciclo ao revelar a resposta progressivamente. */
    streamChunk: 3,
    streamInterval: 12,
  };

  /** Converte o que o backend devolveu para o formato esperado pelo renderizador. */
  function normalize(raw) {
    if (typeof raw === 'string') return { text: raw, bullets: [], sources: [] };
    if (!raw || typeof raw !== 'object') {
      return { text: 'O serviço devolveu uma resposta vazia.', bullets: [], sources: [] };
    }
    return {
      text: raw.text || raw.answer || raw.response || '',
      bullets: Array.isArray(raw.bullets) ? raw.bullets : [],
      closing: raw.closing || '',
      // Só a marca explícita do backend conta: a ausência do campo não é sinal
      // de que a resposta veio inteira, e sim de que ninguém disse nada.
      incomplete: raw.incomplete === true,
      // Qual etapa falhou, quando alguma falhou. Ausente = ninguém falhou.
      stage: raw.stage || null,
      sources: Array.isArray(raw.sources)
        ? raw.sources.map((s, i) => ({
            title: s.title || s.source || `Fonte ${i + 1}`,
            meta: s.meta || [s.journal, s.type].filter(Boolean).join(' • ') || 'Trecho recuperado',
            url: s.url || '#',
            snippet: s.snippet || s.content || s.text || '',
          }))
        : [],
      // Os vizinhos: o ranking inteiro do $vectorSearch, usados e descartados.
      // Como em `incomplete`, só a marca explícita do backend conta — sem
      // `used: true` o vizinho conta como descartado.
      neighbors: Array.isArray(raw.neighbors)
        ? raw.neighbors.map((n) => ({
            noteId: n.note_id || n.noteId || '',
            section: n.section || '',
            score: typeof n.score === 'number' ? n.score : null,
            text: n.text || n.snippet || '',
            used: n.used === true,
          }))
        : [],
    };
  }

  function delay(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  /**
   * Faz uma pergunta ao sistema RAG.
   *
   * @param {string} question
   * @param {object} [opts]
   * @param {(partial: string) => void} [opts.onToken] chamado conforme o texto chega
   * @param {Array}  [opts.history] mensagens anteriores, para backends que usam contexto de conversa
   * @returns {Promise<{text, bullets, closing, incomplete, stage, sources, neighbors}>}
   * @throws {Error} com `stage`, `sources` e `neighbors` quando uma etapa falha
   */
  async function ask(question, opts = {}) {
    const { onToken, history = [] } = opts;

    let answer;

    if (config.mode === 'mock') {
      const [lo, hi] = config.mockLatency;
      await delay(lo + Math.random() * (hi - lo));
      answer = normalize(window.MOCK.resolveAnswer(question));
    } else {
      const res = await fetch(config.endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question, history }),
      });
      if (!res.ok) {
        // O corpo do erro é o que diz qual etapa falhou e o que a recuperação
        // achou antes. Descartá-lo deixaria só o código HTTP na tela.
        const failure = await res.json().catch(() => null);
        const error = new Error(
          (failure && (failure.error || failure.text)) ||
            `O serviço RAG respondeu ${res.status} ${res.statusText}`
        );
        const recovered = failure ? normalize(failure) : null;
        error.stage = (failure && failure.stage) || null;
        error.sources = recovered ? recovered.sources : [];
        error.neighbors = recovered ? recovered.neighbors : [];
        throw error;
      }
      answer = normalize(await res.json());
    }

    // Revela o parágrafo de abertura progressivamente para a interface parecer
    // responsiva. Se depois você migrar para um endpoint de streaming de verdade
    // (SSE / chunked), chame `onToken` a partir do leitor do stream e remova este bloco.
    if (typeof onToken === 'function' && answer.text) {
      for (let i = 0; i < answer.text.length; i += config.streamChunk) {
        onToken(answer.text.slice(0, i + config.streamChunk));
        await delay(config.streamInterval);
      }
      onToken(answer.text);
    }

    return answer;
  }

  return {
    ask,
    normalize,
    get mode() { return config.mode; },
    set mode(v) { config.mode = v; },
    get endpoint() { return config.endpoint; },
    set endpoint(v) { config.endpoint = v; },
    config,
  };
})();
