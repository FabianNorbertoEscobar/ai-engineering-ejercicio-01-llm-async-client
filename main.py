"""Demostración de generación normal y streaming."""

import asyncio
import sys

import anthropic
import openai

from llm_client.base import LLMResponseError
from llm_client.manager import AsyncLLMManager
from llm_client.schemas import ChatMessage, ModelConfig


async def main() -> int:
    manager = AsyncLLMManager()
    try:
        client = manager.create_client()
    except ValueError as error:
        print(f"Error de configuración: {error}", file=sys.stderr)
        return 1

    messages = [
        ChatMessage(role="system", content="Sos un profesor de física. Respondé en dos oraciones."),
        ChatMessage(role="user", content="¿Qué es la entropía?"),
    ]
    config = ModelConfig()
    try:
        print("--- Respuesta completa ---")
        response = await manager.generate(client, messages, config)
        print(f"[{response.provider}] {response.content}")

        print("\n--- Streaming ---")
        received_text = False
        async with asyncio.timeout(30):
            async for text in client.stream(messages, config):
                received_text = True
                print(text, end="", flush=True)
        if not received_text:
            raise LLMResponseError("El proveedor no devolvió texto en streaming.")
        print()
        return 0
    except (openai.AuthenticationError, anthropic.AuthenticationError):
        print("\nError de autenticación: verificá la API key del proveedor.", file=sys.stderr)
    except (openai.RateLimitError, anthropic.RateLimitError):
        print("\nLímite de tasa o cuota alcanzado; revisá el uso y el saldo.", file=sys.stderr)
    except (openai.APIConnectionError, anthropic.APIConnectionError, TimeoutError):
        print("\nError de conexión o tiempo de espera agotado.", file=sys.stderr)
    except (openai.APIError, anthropic.APIError) as error:
        print(f"\nError del proveedor ({type(error).__name__}); revisá modelo y configuración.", file=sys.stderr)
    except LLMResponseError as error:
        print(f"\nError de respuesta: {error}", file=sys.stderr)
    finally:
        await client.close()
    return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
