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
    MissingAPIKeyError,
    ProviderConfigError,
    RetryingLLMClient,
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


class FakeRateLimitError(Exception):
    """Como o SDK de qualquer provider diz 429: `status_code` no erro.

    `groq.RateLimitError` e `anthropic.RateLimitError` sao ambos
    `APIStatusError` com `status_code = 429`. O duble carrega so isso, que e
    tudo o que a camada olha — importar o SDK aqui seria trazer a rede junto.
    """

    status_code = 429


class FlakyLLM:
    """Cliente falso que falha as `failures` primeiras chamadas e depois responde."""

    name = "flaky"
    model = "flaky-model"

    def __init__(self, failures: int, error: Exception | None = None):
        self.remaining = failures
        self.error = error or FakeRateLimitError("429 rate limit")
        self.attempts = 0

    def complete(self, messages, temperature=0.1, max_tokens=DEFAULT_MAX_TOKENS):
        self.attempts += 1
        if self.remaining > 0:
            self.remaining -= 1
            raise self.error
        return LLMResponse(
            text="Resposta depois da espera.",
            model=self.model,
            finish_reason="stop",
        )


def recording_sleep(waits: list[float]):
    """Espera injetada: registra quanto teria dormido, sem dormir de verdade."""
    return waits.append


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

                self.assertEqual(client.client.reasoning_effort, expected)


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


class RateLimitRetryTest(unittest.TestCase):
    """Uma rajada de perguntas nao derruba o sistema: 429 e transitorio.

    A espera entra por parametro — a suite nao pode dormir de verdade.
    """

    def test_a_rate_limited_call_is_retried_and_returns_the_successful_attempt(self):
        client = FlakyLLM(failures=2)
        waits: list[float] = []

        resp = RetryingLLMClient(
            client=client, attempts=3, sleep=recording_sleep(waits)
        ).complete(MESSAGES)

        self.assertEqual(resp.text, "Resposta depois da espera.")
        self.assertEqual(client.attempts, 3)
        self.assertEqual(len(waits), 2)

    def test_the_wait_grows_between_attempts(self):
        """Crescente, nao fixa: repetir no mesmo ritmo nao alivia o provider."""
        waits: list[float] = []

        RetryingLLMClient(
            client=FlakyLLM(failures=3),
            attempts=4,
            base_delay=1.0,
            sleep=recording_sleep(waits),
        ).complete(MESSAGES)

        self.assertEqual(len(waits), 3)
        self.assertLess(waits[0], waits[1])
        self.assertLess(waits[1], waits[2])

    def test_an_error_that_is_not_a_rate_limit_goes_up_without_retry(self):
        client = FlakyLLM(failures=1, error=ValueError("modelo desconhecido"))
        waits: list[float] = []

        with self.assertRaises(ValueError):
            RetryingLLMClient(
                client=client, attempts=3, sleep=recording_sleep(waits)
            ).complete(MESSAGES)

        self.assertEqual(client.attempts, 1)
        self.assertEqual(waits, [])

    def test_exhausted_attempts_are_reported_as_a_generation_failure(self):
        """Nao e falha da recuperacao: quem recusou a chamada foi o provider."""
        client = FlakyLLM(failures=99)
        waits: list[float] = []

        with self.assertRaises(GenerationError) as ctx:
            RetryingLLMClient(
                client=client, attempts=3, sleep=recording_sleep(waits)
            ).complete(MESSAGES)

        self.assertEqual(client.attempts, 3)
        self.assertEqual(len(waits), 2)  # nao espera depois da ultima tentativa
        self.assertIn("flaky-model", str(ctx.exception))

    def test_the_wrapper_answers_for_the_client_it_wraps(self):
        """Mesma Protocol, composto por fora: nenhum caller muda."""
        wrapper = RetryingLLMClient(client=FlakyLLM(failures=0))

        self.assertEqual((wrapper.name, wrapper.model), ("flaky", "flaky-model"))

    def test_the_generation_budget_crosses_the_wrapper(self):
        client = FakeLLM()

        generate(RetryingLLMClient(client=client), MESSAGES, max_tokens=256)

        self.assertEqual(client.calls[0]["max_tokens"], 256)


class ProviderDefaultTest(unittest.TestCase):
    """O provider default e o que o PhysioNet sanciona nominalmente para MIMIC."""

    def setUp(self):
        self.original = {
            k: os.environ.get(k)
            for k in ("LLM_PROVIDER", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_MODEL")
        }
        self.addCleanup(self._restore)
        os.environ["GROQ_API_KEY"] = "chave-de-teste"
        os.environ["ANTHROPIC_API_KEY"] = "chave-de-teste"

    def _restore(self):
        for key, value in self.original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_without_configuration_the_provider_is_anthropic(self):
        os.environ.pop("LLM_PROVIDER", None)

        client = load_llm()

        self.assertEqual(client.name, "anthropic")

    def test_the_provider_comes_from_the_environment(self):
        for value, expected in (("groq", "groq"), ("anthropic", "anthropic"), ("claude", "anthropic")):
            with self.subTest(LLM_PROVIDER=value):
                os.environ["LLM_PROVIDER"] = value

                self.assertEqual(load_llm().name, expected)

    def test_the_loaded_client_survives_a_rate_limit(self):
        """Quem chama `load_llm` ganha a repeticao: nenhum caller a monta na mao."""
        os.environ.pop("LLM_PROVIDER", None)

        client = load_llm()

        self.assertIsInstance(client, RetryingLLMClient)

    def test_the_sdk_does_not_retry_behind_the_wrapper(self):
        """Os dois SDKs repetem 429 sozinhos, duas vezes. Somado ao envoltorio
        seriam nove chamadas ao provider e uma espera que ninguem documenta."""
        for provider in ("anthropic", "groq"):
            with self.subTest(provider=provider):
                client = load_llm(provider=provider)

                self.assertEqual(client.client._client.max_retries, 0)

    def test_an_unknown_provider_says_what_is_accepted(self):
        os.environ["LLM_PROVIDER"] = "antropic"  # typo comum

        with self.assertRaises(ProviderConfigError) as ctx:
            load_llm()

        self.assertIn("antropic", str(ctx.exception))
        self.assertIn("anthropic", str(ctx.exception))

    def test_a_missing_key_says_what_to_configure(self):
        for provider, variable in (("anthropic", "ANTHROPIC_API_KEY"), ("groq", "GROQ_API_KEY")):
            with self.subTest(provider=provider):
                os.environ.pop(variable, None)

                with self.assertRaises(MissingAPIKeyError) as ctx:
                    load_llm(provider=provider)

                message = str(ctx.exception)
                self.assertIn(variable, message)
                self.assertIn("LLM_PROVIDER", message)  # como trocar de provider


if __name__ == "__main__":
    unittest.main()
