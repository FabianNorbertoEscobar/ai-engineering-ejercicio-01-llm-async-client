"""Cliente determinista para practicar sin red ni credenciales."""

import asyncio
from collections.abc import AsyncIterator

from llm_client.base import BaseLLMClient
from llm_client.schemas import ChatMessage, ModelConfig, ModelResponse

RESPUESTA = (
    "La entropía mide la dispersión de la energía y la cantidad de estados "
    "posibles de un sistema."
)


class MockClient(BaseLLMClient):
    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        await asyncio.sleep(0.1)
        return ModelResponse(provider="mock", content=RESPUESTA)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        words = RESPUESTA.split(" ")
        for index, word in enumerate(words):
            await asyncio.sleep(0.05)
            yield word + (" " if index < len(words) - 1 else "")
