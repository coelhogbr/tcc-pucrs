/**
 * mock-data.js — dados de inicializacao da interface.
 *
 * Com o RAG real conectado (rag-client.js em modo 'api'), as respostas vem do
 * backend. Aqui ficam apenas: as sugestoes da tela inicial e a lista de sessoes,
 * que comeca VAZIA — as sessoes sao criadas em memoria conforme o uso e nao
 * persistem (some ao recarregar). `resolveAnswer` e um stub para o modo simulado,
 * hoje desativado.
 */
window.MOCK = (function () {
  'use strict';

  const suggestions = [
    'Me fale sobre um paciente que teve um ataque cardíaco.',
    'Me fale sobre um paciente com cetoacidose diabética.',
    'Me fale sobre um paciente com pneumonia.',
    'Me fale sobre um paciente com diverticulite.',
  ];

  const sessions = [];

  function resolveAnswer() {
    return {
      text: 'Modo simulado desativado. Conecte o RAG (rag-client.js em modo "api").',
      bullets: [],
      sources: [],
    };
  }

  return { suggestions, sessions, resolveAnswer };
})();
