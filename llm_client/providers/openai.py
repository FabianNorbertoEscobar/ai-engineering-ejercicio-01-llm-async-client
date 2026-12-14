"""Adaptador asíncrono para OpenAI."""

from collections.abc import AsyncIterator

from openai import NOT_GIVEN, AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from llm_client.base import BaseLLMClient, LLMResponseError
from llm_client.schemas import ChatMessage, ModelConfig, ModelResponse


def _messages(messages: list[ChatMessage]) -> list[ChatCompletionMessageParam]:
    result: list[ChatCompletionMessageParam] = []
    for message in messages:
        if message.role == "system":
            result.append({"role": "system", "content": message.content})
        elif message.role == "user":
            result.append({"role": "user", "content": message.content})
        else:
            result.append({"role": "assistant", "content": message.content})
    return result


class OpenAIClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str) -> None:
        self.client = AsyncOpenAI(api_key=api_key, max_retries=0)
        self.model = model

    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=_messages(messages),
            max_completion_tokens=config.max_tokens,
            temperature=config.temperature if config.temperature is not None else NOT_GIVEN,
        )
        if not response.choices or not response.choices[0].message.content:
            raise LLMResponseError("OpenAI no devolvió texto en la respuesta.")
        return ModelResponse(provider="openai", content=response.choices[0].message.content)

    async def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=_messages(messages),
            max_completion_tokens=config.max_tokens,
            temperature=config.temperature if config.temperature is not None else NOT_GIVEN,
            stream=True,
        )
        async with stream:
            async for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

    async def close(self) -> None:
        await self.client.close()
