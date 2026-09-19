"""Testes da camada de provider (`tcc_rag.llm`).

Duas seams, nenhuma toca a rede:

- a Protocol `LLMClient`, exercitada por um cliente falso — geracao normal,
  geracao cortada pelo limite de tokens e conteudo vazio;
- o `_client` de cada wrapper, que recebe um duble do SDK e registra o que foi
  enviado ao provider (teto de tokens, esforco de raciocinio).
"""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

from tcc_rag.llm import (
    DEFAULT_MAX_TOKENS,
    AnthropicClient,
    GenerationError,
    GroqClient,
    LLMResponse,
    generate,
    is_truncated,
    load_llm,
)

# Orcamento medido na spec contra `openai/gpt-oss-20b`: uma chamada em
# `reasoning_effort=medium` gastou 810 tokens de completion, 644 deles em
# raciocinio invisivel. O teto default precisa de folga sobre isso.
MEASURED_COMPLETION_TOKENS = 810

MESSAGES = [
    {"role": "system", "content": "Responda so pelo contexto."},
    {"role": "user", "content": "O que houve com o paciente?"},
]


class FakeLLM:
    """Cliente falso no contrato da Protocol: devolve a resposta combinada."""

    name = "fake"
    model = "fake-model"

    def __init__(self, text: str = "O paciente internou por dispneia.", finish_reason: str = "stop"):
        self.response = LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=120,
            completion_tokens=40,
            total_tokens=160,
            finish_reason=finish_reason,
        )
        self.calls: list[dict] = []

    def complete(self, messages, temperature=0.1, max_tokens=DEFAULT_MAX_TOKENS):
        self.calls.append(
            {"messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        )
        return self.response


def fake_groq_sdk(content: str = "Resposta.", finish_reason: str = "stop") -> SimpleNamespace:
    """Duble do SDK `groq`: guarda os kwargs enviados e devolve a forma lida."""
    sent: dict = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(
            model="openai/gpt-oss-20b",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                    finish_reason=finish_reason,
                )
            ],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=40, total_tokens=160),
        )

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return SimpleNamespace(sdk=sdk, sent=sent)


def fake_anthropic_sdk(text: str = "Resposta.", stop_reason: str = "end_turn") -> SimpleNamespace:
    """Duble do SDK `anthropic`: mesma ideia, na forma que a API da Claude devolve."""
    sent: dict = {}

    def create(**kwargs):
        sent.update(kwargs)
        return SimpleNamespace(
            model="claude-sonnet-5",
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason=stop_reason,
            usage=SimpleNamespace(input_tokens=120, output_tokens=40),
        )

    sdk = SimpleNamespace(messages=SimpleNamespace(create=create))
    return SimpleNamespace(sdk=sdk, sent=sent)


class GenerateTest(unittest.TestCase):
    """O que sobe do provider: texto, motivo de parada e falha de geracao."""

    def test_a_normal_generation_returns_the_model_text(self):
        client = FakeLLM(text="O paciente internou por dispneia.")

        resp = generate(client, MESSAGES)

        self.assertEqual(resp.text, "O paciente internou por dispneia.")
        self.assertEqual(resp.finish_reason, "stop")
        self.assertEqual(client.calls[0]["messages"], MESSAGES)

    def test_the_generation_budget_reaches_the_client(self):
        client = FakeLLM()

        generate(client, MESSAGES)
        generate(client, MESSAGES, temperature=0.7, max_tokens=256)

        self.assertEqual(client.calls[0]["max_tokens"], DEFAULT_MAX_TOKENS)
        self.assertEqual(
            (client.calls[1]["temperature"], client.calls[1]["max_tokens"]), (0.7, 256)
        )

    def test_a_generation_cut_by_the_token_limit_keeps_the_partial_text(self):
        client = FakeLLM(text="O paciente internou por", finish_reason="length")

        resp = generate(client, MESSAGES)

        self.assertEqual(resp.text, "O paciente internou por")
        self.assertTrue(is_truncated(resp.finish_reason))

    def test_empty_content_is_a_generation_failure(self):
        for label, text in (("string vazia", ""), ("so espaco", "   \n  ")):
            with self.subTest(content=label):
                with self.assertRaises(GenerationError):
                    generate(FakeLLM(text=text), MESSAGES)

    def test_the_generation_failure_names_the_model(self):
        """A mensagem vai para a UI: precisa dizer o que falhou, nao so que falhou."""
        with self.assertRaises(GenerationError) as ctx:
            generate(FakeLLM(text=""), MESSAGES)

        self.assertIn("fake-model", str(ctx.exception))


class TruncationTest(unittest.TestCase):
    """Cada provider tem seu vocabulario para 'parei no teto de tokens'."""

    def test_reasons_that_mean_a_cut_by_the_token_limit(self):
        for reason, expected in (
            ("length", True),       # Groq / OpenAI
            ("max_tokens", True),   # Anthropic
            ("MAX_TOKENS", True),
            ("stop", False),
            ("end_turn", False),
            ("tool_use", False),
            (None, False),
            ("", False),
        ):
            with self.subTest(finish_reason=reason):
                self.assertEqual(is_truncated(reason), expected)


class ImportTest(unittest.TestCase):
    def test_importing_the_layer_loads_no_provider_sdk(self):
        """`tcc_rag.answer` importa daqui e se diz puro: o SDK so entra em `load_llm`.

        Em subprocesso porque a suite ja carregou os modulos: o que se quer
        medir e o que uma importacao limpa arrasta junto.
        """
        src = str(Path(__file__).resolve().parent.parent / "src")
        code = (
            "import sys, tcc_rag.answer, tcc_rag.llm; "
            "print([m for m in ('groq', 'anthropic', 'pymongo') if m in sys.modules])"
        )
        out = subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": src},
            capture_output=True,
            text=True,
            check=True,
        )

        self.assertEqual(out.stdout.strip(), "[]")


class GroqClientTest(unittest.TestCase):
    def test_the_reasoning_effort_sent_by_default_is_the_lowest(self):
        """'low' literal, nao a constante de producao: o teste nao pode se
        apoiar no valor que ele verifica. Dos tres niveis do provider
        (low/medium/high), o mais baixo e o que deixa mais teto pra resposta."""
        fake = fake_groq_sdk()

        GroqClient(model="openai/gpt-oss-20b", _client=fake.sdk).complete(MESSAGES)

        self.assertEqual(fake.sent["reasoning_effort"], "low")

    def test_the_reasoning_effort_is_configurable(self):
        fake = fake_groq_sdk()

        GroqClient(
            model="openai/gpt-oss-20b", reasoning_effort="medium", _client=fake.sdk
        ).complete(MESSAGES)

        self.assertEqual(fake.sent["reasoning_effort"], "medium")

    def test_turning_the_reasoning_effort_off_sends_no_such_parameter(self):
        """Modelo sem raciocinio (ex: llama) recusa o parametro; da para omitir."""
        fake = fake_groq_sdk()

        GroqClient(
            model="llama-3.1-8b-instant", reasoning_effort=None, _client=fake.sdk
        ).complete(MESSAGES)

        self.assertNotIn("reasoning_effort", fake.sent)

    def test_the_default_token_ceiling_clears_the_measured_budget(self):
        fake = fake_groq_sdk()

        GroqClient(model="openai/gpt-oss-20b", _client=fake.sdk).complete(MESSAGES)

        self.assertEqual(fake.sent["max_tokens"], DEFAULT_MAX_TOKENS)
        self.assertGreaterEqual(DEFAULT_MAX_TOKENS, 2 * MEASURED_COMPLETION_TOKENS)

    def test_the_finish_reason_of_a_cut_generation_reaches_the_response(self):
        fake = fake_groq_sdk(content="O paciente internou por", finish_reason="length")

        resp = GroqClient(model="openai/gpt-oss-20b", _client=fake.sdk).complete(MESSAGES)

        self.assertEqual(resp.finish_reason, "length")
        self.assertTrue(is_truncated(resp.finish_reason))


class LoadLLMTest(unittest.TestCase):
    """O esforco de raciocinio sai do ambiente: em producao ninguem constroi o
    cliente na mao, e trocar de modelo tem de continuar sendo mexer no `.env`."""

    def setUp(self):
        self.original = {k: os.environ.get(k) for k in
                         ("LLM_PROVIDER", "GROQ_API_KEY", "GROQ_MODEL", "GROQ_REASONING_EFFORT")}
        self.addCleanup(self._restore)
        os.environ["GROQ_API_KEY"] = "chave-de-teste"  # o SDK nao chama a rede ao nascer

    def _restore(self):
        for key, value in self.original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_the_reasoning_effort_comes_from_the_environment(self):
        for value, expected in (
            (None, "low"),        # nao configurado: o mais baixo
            ("medium", "medium"),
            ("HIGH", "high"),
            ("", None),           # vazio desliga (modelo que nao raciocina)
            ("  ", None),
        ):
            with self.subTest(GROQ_REASONING_EFFORT=value):
                if value is None:
                    os.environ.pop("GROQ_REASONING_EFFORT", None)
                else:
                    os.environ["GROQ_REASONING_EFFORT"] = value

                client = load_llm(provider="groq", model="openai/gpt-oss-20b")

                self.assertEqual(client.reasoning_effort, expected)


class AnthropicClientTest(unittest.TestCase):
    def test_the_stop_reason_of_a_cut_generation_reaches_the_response(self):
        fake = fake_anthropic_sdk(text="O paciente internou por", stop_reason="max_tokens")

        resp = AnthropicClient(model="claude-sonnet-5", _client=fake.sdk).complete(MESSAGES)

        self.assertEqual(resp.finish_reason, "max_tokens")
        self.assertTrue(is_truncated(resp.finish_reason))

    def test_the_default_token_ceiling_clears_the_measured_budget(self):
        fake = fake_anthropic_sdk()

        AnthropicClient(model="claude-sonnet-5", _client=fake.sdk).complete(MESSAGES)

        self.assertEqual(fake.sent["max_tokens"], DEFAULT_MAX_TOKENS)


if __name__ == "__main__":
    unittest.main()
