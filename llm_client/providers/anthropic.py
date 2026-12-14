"""Adaptador asíncrono para Anthropic."""

from collections.abc import AsyncIterator

from anthropic import NOT_GIVEN, AsyncAnthropic
from anthropic.types import MessageParam

from llm_client.base import BaseLLMClient, LLMResponseError
from llm_client.schemas import ChatMessage, ModelConfig, ModelResponse


def _messages(messages: list[ChatMessage]) -> tuple[str, list[MessageParam]]:
    system = "\n\n".join(m.content for m in messages if m.role == "system")
    rest: list[MessageParam] = []
    for message in messages:
        if message.role == "user":
            rest.append({"role": "user", "content": message.content})
        elif message.role == "assistant":
            rest.append({"role": "assistant", "content": message.content})
    return system, rest


class AnthropicClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str) -> None:
        self.client = AsyncAnthropic(api_key=api_key, max_retries=0)
        self.model = model

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        system, rest = _messages(messages)
        response = await self.client.messages.create(
            model=self.model,
            system=system if system else NOT_GIVEN,
            messages=rest,
            max_tokens=config.max_tokens,
            temperature=config.temperature if config.temperature is not None else NOT_GIVEN,
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        if not text:
            raise LLMResponseError("Anthropic no devolvió texto en la respuesta.")
        return ModelResponse(provider="anthropic", content=text)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        system, rest = _messages(messages)
        async with self.client.messages.stream(
            model=self.model,
            system=system if system else NOT_GIVEN,
            messages=rest,
            max_tokens=config.max_tokens,
            temperature=config.temperature if config.temperature is not None else NOT_GIVEN,
        ) as stream:
            async for text in stream.text_stream:
                yield text

    async def close(self) -> None:
        await self.client.close()
