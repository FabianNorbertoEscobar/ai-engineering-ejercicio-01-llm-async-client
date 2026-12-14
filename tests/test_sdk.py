import json
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from llm_client.manager import AsyncLLMManager
from llm_client.providers.anthropic import AnthropicClient
from llm_client.providers.openai import OpenAIClient
from llm_client.schemas import ChatMessage, ModelConfig

MESSAGES = [
    ChatMessage(role="system", content="Sé breve"),
    ChatMessage(role="user", content="Hola"),
]


class SDKTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_sdk_rate_limit_is_retried_by_manager(self):
        requests = []

        def handle(request):
            requests.append(request)
            if len(requests) == 1:
                return httpx.Response(429, json={
                    "type": "error",
                    "error": {"type": "rate_limit_error", "message": "rate limit"},
                })
            return httpx.Response(200, json={
                "id": "msg_test", "type": "message", "role": "assistant",
                "model": "test-model", "content": [{"type": "text", "text": "Hola"}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            })

        sdk = AsyncAnthropic(
            api_key="test-key",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        )
        with patch("llm_client.providers.anthropic.AsyncAnthropic", return_value=sdk):
            client = AnthropicClient("test-key", "test-model")
        try:
            with patch("llm_client.manager.asyncio.sleep", new_callable=AsyncMock) as sleep:
                response = await AsyncLLMManager().generate(client, MESSAGES, ModelConfig())
        finally:
            await client.close()
        self.assertEqual(response.content, "Hola")
        self.assertEqual(len(requests), 2)
        sleep.assert_awaited_once_with(1)

    async def test_openai_generate_and_stream_with_real_sdk(self):
        requests = []

        def handle(request):
            payload = json.loads(request.content)
            requests.append(payload)
            if payload.get("stream"):
                events = (
                    'data: {"id":"test","object":"chat.completion.chunk",'
                    '"created":0,"model":"test-model","choices":[{"index":0,'
                    '"delta":{"content":"Hola"},"finish_reason":null}]}\n\n'
                    'data: [DONE]\n\n'
                )
                return httpx2.Response(200, text=events, headers={"content-type": "text/event-stream"})
            return httpx2.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 0,
                "model": "test-model", "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Hola"},
                }],
            })

        sdk = AsyncOpenAI(
            api_key="test-key",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
        )
        with patch("llm_client.providers.openai.AsyncOpenAI", return_value=sdk):
            client = OpenAIClient("test-key", "test-model")
        try:
            response = await client.generate(MESSAGES, ModelConfig())
            text = "".join([part async for part in client.stream(MESSAGES, ModelConfig())])
        finally:
            await client.close()
        self.assertEqual(response.content, "Hola")
        self.assertEqual(text, "Hola")
        self.assertEqual(requests[0]["messages"][0], {"role": "system", "content": "Sé breve"})
        self.assertEqual(requests[0]["max_completion_tokens"], 1000)
        self.assertNotIn("temperature", requests[0])
        self.assertTrue(requests[1]["stream"])

    async def test_anthropic_generate_and_stream_with_real_sdk(self):
        requests = []

        def handle(request):
            payload = json.loads(request.content)
            requests.append(payload)
            if payload.get("stream"):
                events = (
                    'event: message_start\n'
                    'data: {"type":"message_start","message":{"id":"msg_test","type":"message",'
                    '"role":"assistant","content":[],"model":"test-model","stop_reason":null,'
                    '"stop_sequence":null,"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
                    'event: content_block_start\n'
                    'data: {"type":"content_block_start","index":0,'
                    '"content_block":{"type":"text","text":""}}\n\n'
                    'event: content_block_delta\n'
                    'data: {"type":"content_block_delta","index":0,'
                    '"delta":{"type":"text_delta","text":"Hola"}}\n\n'
                    'event: content_block_stop\n'
                    'data: {"type":"content_block_stop","index":0}\n\n'
                    'event: message_stop\n'
                    'data: {"type":"message_stop"}\n\n'
                )
                return httpx.Response(200, text=events, headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={
                "id": "msg_test", "type": "message", "role": "assistant",
                "model": "test-model", "content": [{"type": "text", "text": "Hola"}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            })

        sdk = AsyncAnthropic(
            api_key="test-key",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        )
        with patch("llm_client.providers.anthropic.AsyncAnthropic", return_value=sdk):
            client = AnthropicClient("test-key", "test-model")
        try:
            response = await client.generate(MESSAGES, ModelConfig())
            text = "".join([part async for part in client.stream(MESSAGES, ModelConfig())])
        finally:
            await client.close()
        self.assertEqual(response.content, "Hola")
        self.assertEqual(text, "Hola")
        self.assertEqual(requests[0]["system"], "Sé breve")
        self.assertEqual(requests[0]["messages"], [{"role": "user", "content": "Hola"}])
        self.assertEqual(requests[0]["max_tokens"], 1000)
        self.assertNotIn("temperature", requests[0])
        self.assertTrue(requests[1]["stream"])
