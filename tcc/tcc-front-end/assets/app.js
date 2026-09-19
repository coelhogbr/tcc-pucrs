/**
 * app.js — estado da interface, renderização e ligação de eventos.
 *
 * O estado vive em `state`; toda alteração é seguida de uma chamada de renderização.
 * Não há framework aqui de propósito: a aplicação inteira são três arquivos, sem
 * etapa de build.
 */
(function () {
  'use strict';

  /* ------------------------------------------------------------------ *
   * Estado
   * ------------------------------------------------------------------ */

  const state = {
    sessions: window.MOCK.sessions.map((s) => ({ ...s, messages: [...s.messages] })),
    activeId: null,     // null = consulta nova, ainda não salva
    pending: false,     // true enquanto aguarda o RAG
  };

  const el = {
    sessionList: document.getElementById('session-list'),
    transcript: document.getElementById('transcript'),
    scrollArea: document.getElementById('scroll-area'),
    sessionTitle: document.getElementById('session-title'),
    sessionSubtitle: document.getElementById('session-subtitle'),
    composer: document.getElementById('composer'),
    input: document.getElementById('prompt-input'),
    sendBtn: document.getElementById('send-btn'),
    newBtn: document.getElementById('new-session-btn'),
    statusDot: document.getElementById('status-dot'),
    statusLabel: document.getElementById('status-label'),
  };

  const activeSession = () => state.sessions.find((s) => s.id === state.activeId) || null;
  const activeMessages = () => (activeSession() ? activeSession().messages : []);

  /* ------------------------------------------------------------------ *
   * Auxiliares
   * ------------------------------------------------------------------ */

  function escapeHtml(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function titleFrom(question) {
    const clean = question.replace(/\s+/g, ' ').trim();
    return clean.length > 52 ? clean.slice(0, 52).trimEnd() + '…' : clean;
  }

  function scrollToBottom(smooth = true) {
    el.scrollArea.scrollTo({
      top: el.scrollArea.scrollHeight,
      behavior: smooth ? 'smooth' : 'auto',
    });
  }

  function autosize() {
    el.input.style.height = 'auto';
    el.input.style.height = Math.min(el.input.scrollHeight, 192) + 'px';
  }

  /* ------------------------------------------------------------------ *
   * Renderização — barra lateral
   * ------------------------------------------------------------------ */

  function renderSessions() {
    if (!state.sessions.length) {
      el.sessionList.innerHTML =
        '<p class="px-2 text-xs text-slate-400">Nenhuma sessão ainda.</p>';
      return;
    }

    el.sessionList.innerHTML = state.sessions
      .map((s) => {
        const isActive = s.id === state.activeId;
        const wrapper = isActive
          ? 'bg-slate-50 border-slate-200'
          : 'border-transparent hover:bg-slate-50 hover:border-slate-100';
        const icon = isActive ? 'text-sky-600' : 'text-slate-400 group-hover:text-sky-600';
        return `
          <a href="#" data-session-id="${escapeHtml(s.id)}"
             class="group flex items-start space-x-3 p-3 rounded-lg border ${wrapper} transition-colors">
            <iconify-icon icon="lucide:message-square" class="mt-1 ${icon} transition-colors flex-shrink-0"></iconify-icon>
            <div class="overflow-hidden">
              <p class="text-sm font-medium text-slate-800 truncate">${escapeHtml(s.title)}</p>
              <span class="text-[10px] text-slate-400 uppercase tracking-wider">${escapeHtml(s.relativeTime)}</span>
            </div>
          </a>`;
      })
      .join('');
  }

  /* ------------------------------------------------------------------ *
   * Renderização — mensagens
   * ------------------------------------------------------------------ */

  function userMessageHtml(content) {
    return `
      <div class="flex justify-end items-start space-x-4 message-in">
        <div class="max-w-[85%]">
          <div class="bg-sky-600 text-white rounded-2xl rounded-tr-none px-6 py-4 shadow-sm shadow-sky-100">
            <p class="text-sm leading-relaxed whitespace-pre-wrap">${escapeHtml(content)}</p>
          </div>
        </div>
        <div class="w-8 h-8 rounded-lg bg-slate-200 flex-shrink-0 flex items-center justify-center text-slate-600 mt-1">
          <iconify-icon icon="lucide:user"></iconify-icon>
        </div>
      </div>`;
  }

  function bulletsHtml(bullets) {
    if (!bullets || !bullets.length) return '';
    return `
      <ul class="space-y-3">
        ${bullets
          .map(
            (b) => `
          <li class="flex items-start space-x-3">
            <div class="mt-1.5 w-1.5 h-1.5 rounded-full bg-teal-500 flex-shrink-0"></div>
            <p class="text-sm text-slate-700 leading-relaxed">
              ${b.label ? `<span class="font-bold text-slate-900">${escapeHtml(b.label)}:</span> ` : ''}${escapeHtml(b.text)}
            </p>
          </li>`
          )
          .join('')}
      </ul>`;
  }

  function sourcesHtml(sources) {
    if (!sources || !sources.length) return '';
    return `
      <div class="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-4">
        <div class="flex items-center space-x-2 border-b border-slate-100 pb-3">
          <iconify-icon icon="lucide:library" class="text-teal-600 text-lg"></iconify-icon>
          <h4 class="text-xs font-bold text-slate-900 uppercase tracking-wider">Fontes Recuperadas (${sources.length})</h4>
        </div>
        <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
          ${sources
            .map(
              (s, i) => `
            <a href="${escapeHtml(s.url || '#')}" title="${escapeHtml(s.snippet || s.title)}"
               class="group p-3 border border-slate-100 rounded-lg hover:bg-slate-50 hover:border-slate-200 transition-all flex items-start space-x-3">
              <span class="text-[10px] font-bold text-teal-600 bg-teal-50 w-5 h-5 flex-shrink-0 flex items-center justify-center rounded border border-teal-100 group-hover:bg-teal-600 group-hover:text-white transition-colors">${i + 1}</span>
              <div class="flex-1 min-w-0">
                <p class="text-xs font-semibold text-slate-800 line-clamp-1">${escapeHtml(s.title)}</p>
                <p class="text-[10px] text-slate-400 uppercase tracking-tighter mt-0.5">${escapeHtml(s.meta)}</p>
              </div>
            </a>`
            )
            .join('')}
        </div>
      </div>`;
  }

  /**
   * Painel de vizinhos: o ranking que a busca vetorial devolveu, inteiro.
   *
   * `sources` mostra o que o modelo leu; isto mostra o que o sistema considerou
   * e o que ele deixou de fora — no modo caso a resposta ancora numa nota só, e
   * sem os descartados essa escolha é invisível. Cada linha abre no trecho
   * completo, que já veio no payload: expandir não chama o backend.
   */
  function neighborsHtml(neighbors) {
    if (!neighbors || !neighbors.length) return '';
    // Quantos VIZINHOS entraram no contexto — não o tamanho do contexto. No modo
    // caso ele é montado a partir da nota escolhida e inclui seções que a busca
    // nunca rankeou; essas aparecem em `sources`, não aqui.
    const used = neighbors.filter((n) => n.used).length;
    return `
      <div class="bg-white border border-slate-200 rounded-xl p-5 shadow-sm space-y-4">
        <div class="flex items-center justify-between gap-3 border-b border-slate-100 pb-3">
          <div class="flex items-center space-x-2 min-w-0">
            <iconify-icon icon="lucide:list-ordered" class="text-sky-600 text-lg"></iconify-icon>
            <h4 class="text-xs font-bold text-slate-900 uppercase tracking-wider truncate">Vizinhos Considerados (${neighbors.length})</h4>
          </div>
          <p class="text-[10px] font-semibold uppercase tracking-wider text-slate-400 flex-shrink-0">
            ${used} de ${neighbors.length} no contexto · ${neighbors.length - used} descartados
          </p>
        </div>
        <div class="space-y-1.5 max-h-[30rem] overflow-y-auto custom-scrollbar pr-1">
          ${neighbors.map(neighborRowHtml).join('')}
        </div>
        <p class="text-[10px] text-slate-400 leading-relaxed">
          Ordem e score como o $vectorSearch devolveu. Clique em um vizinho para ler o trecho inteiro.
          No modo caso o contexto traz também as seções da nota escolhida que não estavam entre os
          vizinhos — a contagem acima é de vizinhos, e as seções lidas estão em Fontes Recuperadas.
        </p>
      </div>`;
  }

  /** Uma linha do painel: fechada cabe numa linha, aberta mostra o trecho todo. */
  function neighborRowHtml(n, i) {
    const tone = n.used
      ? { box: 'border-teal-200 bg-teal-50/60', badge: 'bg-teal-600 text-white', icon: 'lucide:check', label: 'No contexto' }
      : { box: 'border-slate-200 bg-white', badge: 'bg-slate-100 text-slate-500', icon: 'lucide:minus', label: 'Descartado' };
    const excerpt = n.text
      ? escapeHtml(n.text)
      : '<span class="italic text-slate-400">Sem trecho no payload.</span>';
    return `
      <details class="neighbor-row border ${tone.box} rounded-lg">
        <summary class="flex items-center gap-2 px-3 py-2 cursor-pointer select-none">
          <span class="w-4 flex-shrink-0 text-right text-[10px] font-bold text-slate-400">${i + 1}</span>
          <span class="flex-shrink-0 inline-flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-bold uppercase tracking-wider ${tone.badge}">
            <iconify-icon icon="${tone.icon}"></iconify-icon>${tone.label}
          </span>
          <span class="flex-1 min-w-0 truncate text-xs text-slate-700">
            <span class="font-semibold text-slate-900">${escapeHtml(n.section)}</span>
            <span class="text-slate-400"> · ${escapeHtml(n.noteId)}</span>
          </span>
          <span class="flex-shrink-0 text-[11px] font-mono text-slate-500" title="Score de similaridade">${scoreLabel(n.score)}</span>
          <iconify-icon icon="lucide:chevron-down" class="neighbor-chevron flex-shrink-0 text-slate-400"></iconify-icon>
        </summary>
        <p class="mx-3 mb-3 mt-1 border-t border-slate-100 pt-2 text-xs leading-relaxed text-slate-600 whitespace-pre-wrap">${excerpt}</p>
      </details>`;
  }

  /** Score com três casas; ausente vira travessão em vez de "null" na tela. */
  function scoreLabel(score) {
    return typeof score === 'number' ? score.toFixed(3) : '—';
  }

  /** Tarja de aviso dentro da bolha da resposta: o que o texto abaixo não diz. */
  function noticeHtml(icon, lead, body) {
    return `
      <div class="flex items-start space-x-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2">
        <iconify-icon icon="${icon}" class="text-amber-600 mt-0.5 flex-shrink-0"></iconify-icon>
        <p class="text-xs text-amber-900 leading-relaxed">
          <span class="font-bold">${lead}</span> ${body}
        </p>
      </div>`;
  }

  /** Cortada pelo limite de tokens: o aviso vem acima do texto que ele corta. */
  function incompleteNoticeHtml() {
    return noticeHtml(
      'lucide:scissors',
      'Resposta incompleta.',
      'A geração parou no limite de tokens — o texto abaixo está cortado. ' +
        'Refaça a pergunta de forma mais estreita.'
    );
  }

  /**
   * Bolha sem texto, sem bullets e sem encerramento nunca fica em branco.
   * Conteúdo vazio do provider vira falha de geração antes de chegar aqui; o que
   * sobra para esta guarda é a resposta que só tinha marcação e não sobreviveu
   * à montagem.
   */
  function noContentHtml() {
    return noticeHtml(
      'lucide:file-question',
      'O modelo não gerou resposta.',
      'A recuperação rodou — as fontes abaixo, quando houver, são o que foi ' +
        'encontrado. Refaça a pergunta.'
    );
  }

  function hasContent(answer) {
    return Boolean(answer.text || answer.closing || (answer.bullets && answer.bullets.length));
  }

  function assistantMessageHtml(answer) {
    return `
      <div class="flex justify-start items-start space-x-4 message-in">
        <div class="w-8 h-8 rounded-lg bg-teal-600 flex-shrink-0 flex items-center justify-center text-white mt-1 shadow-sm">
          <iconify-icon icon="lucide:bot"></iconify-icon>
        </div>
        <div class="max-w-[85%] space-y-6 min-w-0">
          <div class="bg-slate-50 border border-slate-100 rounded-2xl rounded-tl-none px-6 py-5 space-y-4">
            ${!hasContent(answer) ? noContentHtml() : ''}
            ${answer.incomplete ? incompleteNoticeHtml() : ''}
            ${answer.text ? `<p class="text-sm text-slate-800 leading-relaxed">${escapeHtml(answer.text)}</p>` : ''}
            ${bulletsHtml(answer.bullets)}
            ${answer.closing ? `<p class="text-sm text-slate-600 leading-relaxed">${escapeHtml(answer.closing)}</p>` : ''}
          </div>
          ${sourcesHtml(answer.sources)}
          ${neighborsHtml(answer.neighbors)}
        </div>
      </div>`;
  }

  /**
   * Título e explicação por etapa que falhou. Culpar a recuperação quando quem
   * recusou a chamada foi o provider de geração manda o pesquisador procurar o
   * problema no lugar errado — e some com as fontes que ele já podia ler.
   */
  const STAGE_FAILURES = {
    retrieval: {
      title: 'Falha na recuperação',
      hint: 'A busca no corpus não completou — nenhuma seção chegou a ser recuperada.',
    },
    generation: {
      title: 'Falha na geração',
      hint: 'A recuperação funcionou: as fontes abaixo são o que foi encontrado. ' +
        'Quem falhou foi o provider do modelo — refaça a pergunta em instantes.',
    },
  };

  const UNKNOWN_FAILURE = {
    title: 'Falha no sistema',
    hint: 'Verifique se o serviço RAG está em execução e se RAG.endpoint está correto.',
  };

  function errorMessageHtml(info) {
    const stage = STAGE_FAILURES[info.stage] || UNKNOWN_FAILURE;
    return `
      <div class="flex justify-start items-start space-x-4 message-in">
        <div class="w-8 h-8 rounded-lg bg-rose-500 flex-shrink-0 flex items-center justify-center text-white mt-1 shadow-sm">
          <iconify-icon icon="lucide:alert-circle"></iconify-icon>
        </div>
        <div class="max-w-[85%] space-y-6 min-w-0">
          <div class="bg-rose-50 border border-rose-100 rounded-2xl rounded-tl-none px-6 py-4 space-y-2">
            <p class="text-sm font-semibold text-rose-900">${escapeHtml(stage.title)}</p>
            <p class="text-sm text-rose-800 leading-relaxed">${escapeHtml(info.message || '')}</p>
            <p class="text-xs text-rose-700 leading-relaxed">${escapeHtml(stage.hint)}</p>
          </div>
          ${sourcesHtml(info.sources)}
          ${neighborsHtml(info.neighbors)}
        </div>
      </div>`;
  }

  function emptyStateHtml() {
    return `
      <div class="flex flex-col items-center justify-center text-center py-16 message-in">
        <div class="w-16 h-16 rounded-2xl bg-sky-50 border border-sky-100 flex items-center justify-center text-sky-600 mb-5">
          <iconify-icon icon="lucide:stethoscope" class="text-3xl"></iconify-icon>
        </div>
        <h3 class="font-display text-2xl font-bold text-slate-900">Consulte o corpus MIMIC</h3>
        <p class="text-sm text-slate-500 mt-2 max-w-md leading-relaxed">
          As perguntas são respondidas a partir de notas clínicas, tabelas laboratoriais e literatura de
          referência indexadas localmente. Toda resposta cita os trechos que a fundamentaram.
        </p>
        <div class="grid grid-cols-1 md:grid-cols-2 gap-3 mt-8 w-full max-w-2xl">
          ${window.MOCK.suggestions
            .map(
              (s) => `
            <button type="button" data-suggestion="${escapeHtml(s)}"
              class="group text-left p-4 border border-slate-200 rounded-xl hover:border-sky-200 hover:bg-sky-50/50 transition-all flex items-start space-x-3">
              <iconify-icon icon="lucide:sparkles" class="text-teal-600 mt-0.5 flex-shrink-0"></iconify-icon>
              <span class="text-sm text-slate-700 group-hover:text-slate-900 leading-snug">${escapeHtml(s)}</span>
            </button>`
            )
            .join('')}
        </div>
      </div>`;
  }

  function typingIndicatorHtml() {
    return `
      <div id="typing-indicator" class="flex justify-start items-start space-x-4 message-in">
        <div class="w-8 h-8 rounded-lg bg-teal-600 flex-shrink-0 flex items-center justify-center text-white mt-1 shadow-sm">
          <iconify-icon icon="lucide:bot"></iconify-icon>
        </div>
        <div class="bg-slate-50 border border-slate-100 rounded-2xl rounded-tl-none px-6 py-5">
          <div class="flex items-center space-x-3">
            <div class="flex items-center space-x-1.5">
              <span class="typing-dot w-2 h-2 rounded-full bg-teal-500 inline-block"></span>
              <span class="typing-dot w-2 h-2 rounded-full bg-teal-500 inline-block"></span>
              <span class="typing-dot w-2 h-2 rounded-full bg-teal-500 inline-block"></span>
            </div>
            <span class="text-xs font-medium text-slate-400 uppercase tracking-wider">Consultando o índice MIMIC</span>
          </div>
        </div>
      </div>`;
  }

  /* ------------------------------------------------------------------ *
   * Renderização — página
   * ------------------------------------------------------------------ */

  function renderTranscript() {
    const messages = activeMessages();

    if (!messages.length) {
      el.transcript.innerHTML = emptyStateHtml();
      return;
    }

    el.transcript.innerHTML = messages
      .map((m) => {
        if (m.role === 'user') return userMessageHtml(m.content);
        if (m.role === 'error') return errorMessageHtml(m.content);
        return assistantMessageHtml(m.content);
      })
      .join('');
  }

  function renderHeader() {
    const session = activeSession();
    el.sessionTitle.textContent = session ? session.title : 'Nova Consulta';

    if (!session) {
      el.sessionSubtitle.textContent =
        'Consultas com geração aumentada por recuperação sobre o corpus clínico MIMIC';
      return;
    }

    const count = session.messages.filter((m) => m.role === 'user').length;
    const label = count === 1 ? 'pergunta' : 'perguntas';
    el.sessionSubtitle.textContent = `${count} ${label} · ${session.relativeTime}`;
  }

  function renderStatus() {
    const isMock = window.RAG.mode === 'mock';
    el.statusDot.className = `w-2 h-2 rounded-full ${isMock ? 'bg-amber-400' : 'bg-teal-500'}`;
    el.statusLabel.textContent = isMock ? 'Modo Simulado' : 'RAG Conectado';
  }

  function render() {
    renderSessions();
    renderTranscript();
    renderHeader();
    renderStatus();
  }

  /* ------------------------------------------------------------------ *
   * Ações
   * ------------------------------------------------------------------ */

  function setPending(pending) {
    state.pending = pending;
    el.sendBtn.disabled = pending;
    el.input.disabled = pending;
  }

  function openSession(id) {
    state.activeId = id;
    render();
    scrollToBottom(false);
    el.input.focus();
  }

  function newSession() {
    state.activeId = null;
    el.input.value = '';
    autosize();
    render();
    el.input.focus();
  }

  async function submitQuestion(question) {
    if (!question.trim() || state.pending) return;

    // Uma pergunta feita em uma consulta em branco cria a sessão.
    if (!activeSession()) {
      const session = {
        id: 'sess-' + Date.now(),
        title: titleFrom(question),
        relativeTime: 'Agora mesmo',
        messages: [],
      };
      state.sessions.unshift(session);
      state.activeId = session.id;
    }

    const session = activeSession();
    session.messages.push({ role: 'user', content: question });

    setPending(true);
    render();
    scrollToBottom();

    // O indicador de digitação fica fora de `messages` para nunca entrar no histórico.
    el.transcript.insertAdjacentHTML('beforeend', typingIndicatorHtml());
    scrollToBottom();

    try {
      const history = session.messages
        .filter((m) => m.role === 'user' || m.role === 'assistant')
        .map((m) => ({
          role: m.role,
          content: typeof m.content === 'string' ? m.content : m.content.text,
        }));

      const answer = await window.RAG.ask(question, { history });
      session.messages.push({ role: 'assistant', content: answer });
    } catch (err) {
      session.messages.push({
        role: 'error',
        content: {
          message: err && err.message ? err.message : String(err),
          stage: (err && err.stage) || null,
          sources: (err && err.sources) || [],
          neighbors: (err && err.neighbors) || [],
        },
      });
    } finally {
      setPending(false);
      render();
      scrollToBottom();
      el.input.focus();
    }
  }

  /* ------------------------------------------------------------------ *
   * Eventos
   * ------------------------------------------------------------------ */

  el.composer.addEventListener('submit', (e) => {
    e.preventDefault();
    const question = el.input.value;
    el.input.value = '';
    autosize();
    submitQuestion(question);
  });

  el.input.addEventListener('input', autosize);

  el.input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      el.composer.requestSubmit();
    }
  });

  el.newBtn.addEventListener('click', newSession);

  el.sessionList.addEventListener('click', (e) => {
    const link = e.target.closest('[data-session-id]');
    if (!link) return;
    e.preventDefault();
    openSession(link.dataset.sessionId);
  });

  el.transcript.addEventListener('click', (e) => {
    const chip = e.target.closest('[data-suggestion]');
    if (!chip) return;
    submitQuestion(chip.dataset.suggestion);
  });

  // Ctrl/Cmd+K inicia uma nova consulta.
  document.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      newSession();
    }
  });

  /* ------------------------------------------------------------------ *
   * Inicialização
   * ------------------------------------------------------------------ */

  render();
  autosize();
  el.input.focus();

  // Exposto para uso no console: RAG.mode = 'api' alterna para o backend real.
  window.__app = { state, render };
})();
