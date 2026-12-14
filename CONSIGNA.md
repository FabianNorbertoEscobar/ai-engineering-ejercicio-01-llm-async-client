# Pre-entrega 1: cliente de LLM robusto y asíncrono

Consigna y criterios de evaluación publicados en la plataforma de Coderhouse,
organizados para facilitar su consulta.

## Objetivo

Entregar un repositorio con un **Unified Async LLM Client**: una clase o un
conjunto de clases en Python 3.12 que permita:

- Instanciar OpenAI o Anthropic bajo una interfaz común e intercambiable.
- Realizar todas las llamadas a los modelos de forma no bloqueante con
  `async`/`await`.
- Obtener la respuesta completa o recibir tokens mediante un generador
  asíncrono.
- Validar con Pydantic los mensajes de entrada y la configuración del modelo.

La preentrega amplía el ejercicio de «Abstracción de clientes y configuración
robusta» con generación, streaming y manejo de errores.

## Pasos y requisitos

1. **Entorno:** crear un entorno virtual con Python 3.12 e instalar `openai`,
   `anthropic`, `pydantic` y `python-dotenv`.
2. **Esquemas:** crear `schemas.py` con los modelos Pydantic `ChatMessage`
   (`role` y `content`) y `ModelConfig` (`temperature` entre 0 y 2, y
   `max_tokens` mayor que 0). Definirlos primero ayuda a evitar errores con
   diccionarios anidados.
3. **Interfaz:** definir la clase abstracta `BaseLLMClient`, con `generate()`
   asíncrono para la respuesta completa y `stream()` para entregar fragmentos
   mediante un generador asíncrono.
4. **Proveedores:** implementar `OpenAIClient` y `AnthropicClient` como
   subclases de `BaseLLMClient`, usando los SDK oficiales `AsyncOpenAI` y
   `AsyncAnthropic`.
5. **Gestor:** crear `AsyncLLMManager` para leer `LLM_PROVIDER` desde el
   `.env` y devolver el cliente correspondiente (`openai` o `anthropic`).
6. **Streaming:** recorrer el stream del SDK con `async for` y entregar con
   `yield` los fragmentos de texto a medida que llegan.
7. **Errores:** capturar errores de red y límite de tasa y comunicar el fallo de
   manera controlada, sin que se corte el programa. Una clave inválida o un
   límite de cuota tampoco deben romper el flujo principal; la consigna propone
   un mensaje estructurado o reintentos.
8. **Validación manual:** crear `main.py` para cargar el `.env`, usar el
   gestor y preguntar «¿Qué es la entropía?» tanto en modo normal como en
   streaming.
9. **Documentación:** incluir un `README.md` con las instrucciones para
   ejecutar `main.py` y las variables de entorno necesarias, junto con un
   `.env.example`.

### Errores que deben evitarse

- Usar el SDK síncrono dentro de una función asíncrona, ya que bloquea el event
  loop mientras espera la respuesta. Las llamadas al cliente asíncrono deben
  esperarse con `await`.
- Dejar que una excepción por clave inválida o límite de cuota interrumpa el
  flujo principal del programa.

## Entrega

Pegar en la plataforma la URL pública y accesible del repositorio de GitHub,
GitLab o Bitbucket. El entregable es **código**, no un documento ni un PDF, y
debe incluir:

- Los clientes asíncronos de OpenAI y Anthropic, su clase base y el gestor.
- `schemas.py` con los modelos Pydantic.
- `main.py` para probar la generación normal y el streaming.
- `.env.example` y un `README.md` con las variables y los pasos de ejecución.

No se requiere un informe aparte: la explicación va en el `README.md`. Las
claves reales deben mantenerse fuera del repositorio.

## Criterios de evaluación

El mínimo para aprobar es **70 sobre 100**:

1. **Abstracción de proveedores — 35 %:** se evalúan la clase base abstracta,
   los dos clientes que heredan de ella y `AsyncLLMManager`, que selecciona
   OpenAI o Anthropic según `LLM_PROVIDER`.
2. **Implementación de streaming asíncrono — 25 %:** se evalúa el manejo de
   generadores asíncronos para procesar tokens en tiempo real.
3. **Validación de esquemas con Pydantic — 20 %:** se evalúa el uso de Pydantic
   para garantizar la integridad y los rangos de los parámetros de entrada.
4. **Resiliencia y manejo de errores — 20 %:** se evalúa la capacidad de
   manejar fallos de red y límites de tasa sin interrumpir el flujo del
   programa.
