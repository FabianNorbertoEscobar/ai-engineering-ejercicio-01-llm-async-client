import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import openai
from pydantic import ValidationError

from llm_client.base import BaseLLMClient, LLMResponseError
from llm_client.manager import AsyncLLMManager
from llm_client.providers.anthropic import AnthropicClient
from llm_client.providers.mock import RESPUESTA, MockClient
from llm_client.providers.openai import OpenAIClient
from llm_client.schemas import ChatMessage, ModelConfig, ModelResponse
from main import main

MESSAGES = [
    ChatMessage(role="system", content="Respondé brevemente."),
    ChatMessage(role="user", content="¿Qué es la entropía?"),
]


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False
        self.text_stream = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk


class SchemaTests(unittest.TestCase):
    def test_invalid_messages_and_parameters_are_rejected(self):
        for values in (
            {"role": "other", "content": "hola"},
            {"role": "user", "content": ""},
        ):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                ChatMessage(**values)
        for values in (
            {"temperature": -0.1},
            {"temperature": 2.1},
            {"max_tokens": 0},
        ):
            with self.subTest(values=values), self.assertRaises(ValidationError):
                ModelConfig(**values)
        self.assertEqual(ModelConfig(temperature=0, max_tokens=1).temperature, 0)
        self.assertEqual(ModelConfig(temperature=2).temperature, 2)


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_mock_generate_and_stream_return_same_text(self):
        client = MockClient()
        with patch("llm_client.providers.mock.asyncio.sleep", new_callable=AsyncMock):
            response = await client.generate(MESSAGES, ModelConfig())
            text = "".join([part async for part in client.stream(MESSAGES, ModelConfig())])
        self.assertEqual(response.provider, "mock")
        self.assertEqual(response.content, RESPUESTA)
        self.assertEqual(text, response.content)

    async def test_openai_request_and_stream(self):
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Hola"))])
        chunks = [
            SimpleNamespace(choices=[]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Ho"))]),
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="la"))]),
        ]
        stream = FakeStream(chunks)
        create = AsyncMock(side_effect=[response, stream])
        with patch("llm_client.providers.openai.AsyncOpenAI") as sdk:
            sdk.return_value.chat.completions.create = create
            client = OpenAIClient("test-key", "test-model")
            result = await client.generate(MESSAGES, ModelConfig())
            text = "".join([part async for part in client.stream(MESSAGES, ModelConfig())])
        self.assertEqual(result.content, "Hola")
        self.assertEqual(text, "Hola")
        self.assertTrue(stream.closed)
        self.assertEqual(create.call_args_list[0].kwargs["messages"][0]["role"], "system")
        self.assertIs(create.call_args_list[0].kwargs["temperature"], openai.NOT_GIVEN)
        self.assertTrue(create.call_args_list[1].kwargs["stream"])

    async def test_anthropic_system_text_blocks_and_stream(self):
        blocks = [
            SimpleNamespace(type="text", text="Ho"),
            SimpleNamespace(type="other"),
            SimpleNamespace(type="text", text="la"),
        ]
        stream = FakeStream(["Ho", "la"])
        with patch("llm_client.providers.anthropic.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=SimpleNamespace(content=blocks))
            sdk.return_value.messages.stream.return_value = stream
            client = AnthropicClient("test-key", "test-model")
            result = await client.generate(MESSAGES, ModelConfig(temperature=0.5))
            text = "".join([part async for part in client.stream(MESSAGES, ModelConfig())])
            args = sdk.return_value.messages.create.call_args.kwargs
        self.assertEqual(result.content, "Hola")
        self.assertEqual(text, "Hola")
        self.assertTrue(stream.closed)
        self.assertEqual(args["system"], "Respondé brevemente.")
        self.assertEqual(args["messages"], [{"role": "user", "content": "¿Qué es la entropía?"}])
        self.assertEqual(args["temperature"], 0.5)

    async def test_empty_provider_response_is_an_error(self):
        with patch("llm_client.providers.openai.AsyncOpenAI") as sdk:
            sdk.return_value.chat.completions.create = AsyncMock(
                return_value=SimpleNamespace(choices=[])
            )
            with self.assertRaises(LLMResponseError):
                await OpenAIClient("test-key", "test-model").generate(MESSAGES, ModelConfig())
        with patch("llm_client.providers.anthropic.AsyncAnthropic") as sdk:
            sdk.return_value.messages.create = AsyncMock(return_value=SimpleNamespace(content=[]))
            with self.assertRaises(LLMResponseError):
                await AnthropicClient("test-key", "test-model").generate(MESSAGES, ModelConfig())


class ManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_selection_missing_key_and_unknown_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / "missing.env"
            with patch.dict(os.environ, {"LLM_PROVIDER": "mock"}, clear=True):
                self.assertIsInstance(AsyncLLMManager(env_path).create_client(), MockClient)
            for provider in ("openai", "anthropic", "desconocido"):
                with self.subTest(provider=provider):
                    with patch.dict(os.environ, {"LLM_PROVIDER": provider}, clear=True):
                        with self.assertRaises(ValueError):
                            AsyncLLMManager(env_path).create_client()
            for provider, key, factory_name in (
                ("openai", "OPENAI_API_KEY", "OpenAIClient"),
                ("anthropic", "ANTHROPIC_API_KEY", "AnthropicClient"),
            ):
                with self.subTest(provider=provider):
                    with patch.dict(os.environ, {"LLM_PROVIDER": provider, key: "test-key"}, clear=True):
                        with patch(f"llm_client.manager.{factory_name}") as factory:
                            AsyncLLMManager(env_path).create_client()
                            factory.assert_called_once()

    async def test_env_file_and_environment_precedence(self):
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text("LLM_PROVIDER=mock\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                self.assertIsInstance(AsyncLLMManager(env_path).create_client(), MockClient)
            with patch.dict(os.environ, {"LLM_PROVIDER": "invalid"}, clear=True):
                with self.assertRaises(ValueError):
                    AsyncLLMManager(env_path).create_client()

    async def test_default_env_file_is_in_project_root(self):
        with patch("llm_client.manager.load_dotenv") as load:
            AsyncLLMManager()
        load.assert_called_once_with(Path(__file__).resolve().parent.parent / ".env")

    async def test_retry_and_exhaustion_on_timeout(self):
        client = unittest.mock.Mock(spec=BaseLLMClient)
        client.generate = AsyncMock(side_effect=[TimeoutError(), ModelResponse(provider="mock", content="ok")])
        with patch("llm_client.manager.asyncio.sleep", new_callable=AsyncMock) as sleep:
            result = await AsyncLLMManager().generate(client, MESSAGES, ModelConfig())
        self.assertEqual(result.content, "ok")
        self.assertEqual(client.generate.await_count, 2)
        sleep.assert_awaited_once_with(1)

        client.generate = AsyncMock(side_effect=TimeoutError())
        with patch("llm_client.manager.asyncio.sleep", new_callable=AsyncMock) as sleep:
            with self.assertRaises(TimeoutError):
                await AsyncLLMManager().generate(client, MESSAGES, ModelConfig())
        self.assertEqual(client.generate.await_count, 3)
        self.assertEqual(sleep.await_count, 2)

    async def test_authentication_error_is_not_retried(self):
        request = httpx.Request("POST", "https://example.test")
        response = httpx.Response(401, request=request)
        error = openai.AuthenticationError("invalid key", response=response, body=None)
        client = unittest.mock.Mock(spec=BaseLLMClient)
        client.generate = AsyncMock(side_effect=error)
        with self.assertRaises(openai.AuthenticationError):
            await AsyncLLMManager().generate(client, MESSAGES, ModelConfig())
        self.assertEqual(client.generate.await_count, 1)

    async def test_main_reports_stream_failure_and_closes(self):
        class BrokenStream(MockClient):
            def __init__(self):
                self.close = AsyncMock()

            async def stream(self, messages, config):
                yield "parcial"
                raise TimeoutError()

        client = BrokenStream()
        with patch("main.AsyncLLMManager") as manager:
            manager.return_value.create_client.return_value = client
            manager.return_value.generate = AsyncMock(
                return_value=ModelResponse(provider="mock", content="ok")
            )
            self.assertEqual(await main(), 1)
        client.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
