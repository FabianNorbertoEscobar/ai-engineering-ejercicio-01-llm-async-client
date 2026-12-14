"""Contrato común para generación y streaming."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from llm_client.schemas import ChatMessage, ModelConfig, ModelResponse


class LLMResponseError(Exception):
    """El proveedor respondió sin texto utilizable."""


class BaseLLMClient(ABC):
    @abstractmethod
    async def generate(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> ModelResponse:
        """Devuelve la respuesta completa."""

    @abstractmethod
    def stream(
        self, messages: list[ChatMessage], config: ModelConfig
    ) -> AsyncIterator[str]:
        """Entrega fragmentos a medida que llegan."""

    async def close(self) -> None:
        """Libera recursos del cliente, si corresponde."""
