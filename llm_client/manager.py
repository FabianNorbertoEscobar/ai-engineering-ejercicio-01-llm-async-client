"""Selección de proveedor y reintentos para respuestas completas."""

import asyncio
import os
from pathlib import Path

import anthropic
import openai
from dotenv import load_dotenv

from llm_client.base import BaseLLMClient
from llm_client.providers.anthropic import AnthropicClient
from llm_client.providers.mock import MockClient
from llm_client.providers.openai import OpenAIClient
from llm_client.schemas import ChatMessage, ModelConfig, ModelResponse

TEMPORARY_ERRORS = (
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    TimeoutError,
)


class AsyncLLMManager:
    def __init__(self, env_path: Path | None = None) -> None:
        load_dotenv(env_path or Path(__file__).resolve().parent.parent / ".env")

    def create_client(self) -> BaseLLMClient:
        provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
        if provider == "mock":
            return MockClient()
        if provider == "openai":
            key = os.getenv("OPENAI_API_KEY", "").strip()
            if not key:
                raise ValueError("Falta OPENAI_API_KEY para el proveedor openai.")
            return OpenAIClient(key, os.getenv("OPENAI_MODEL", "gpt-6-luna"))
        if provider == "anthropic":
            key = os.getenv("ANTHROPIC_API_KEY", "").strip()
            if not key:
                raise ValueError("Falta ANTHROPIC_API_KEY para el proveedor anthropic.")
            return AnthropicClient(key, os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"))
        raise ValueError(f"Proveedor desconocido: {provider!r}. Usá mock, openai o anthropic.")

    async def generate(
        self, client: BaseLLMClient, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        for attempt in range(3):
            try:
                async with asyncio.timeout(30):
                    return await client.generate(messages, config)
            except TEMPORARY_ERRORS:
                if attempt == 2:
                    raise
                print(f"Error temporal. Reintentando ({attempt + 2}/3)...", flush=True)
                await asyncio.sleep(2**attempt)
        raise RuntimeError("No se pudo completar la generación.")
