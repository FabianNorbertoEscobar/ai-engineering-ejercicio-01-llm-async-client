# Pre-entrega 1 · Cliente asíncrono de LLM

Cliente unificado para consultar OpenAI o Anthropic desde Python con una misma
interfaz. Incluye un proveedor `mock` para explorar y probar el flujo sin
credenciales, conexión a Internet ni consumo de las API.

Proyecto del curso de AI Engineering de Coderhouse. La consigna y la rúbrica
están en [CONSIGNA.md](CONSIGNA.md). Este repositorio forma parte del
[repositorio de ejercicios](https://github.com/FabianNorbertoEscobar/ai-engineering-ejercicios)
como submódulo Git.

## Funcionalidades

- Selección de proveedor con `LLM_PROVIDER`: `mock`, `openai` o `anthropic`.
- Generación asíncrona de una respuesta completa y streaming de fragmentos de
  texto usando el mismo contrato.
- Validación de mensajes y parámetros con Pydantic: roles, contenido,
  temperatura entre 0 y 2 y cantidad positiva de tokens.
- Tres intentos para la generación completa ante errores temporales de red,
  límite de tasa, error interno del proveedor o timeout, con esperas
  exponenciales de 1 y 2 segundos.
- Tiempo límite de 30 segundos por intento de generación y de 30 segundos para
  la demostración de streaming. Los errores de configuración, autenticación,
  red y proveedor se muestran sin exponer claves.

El streaming **no se reintenta automáticamente**: si falla después de mostrar
texto, reanudarlo podría duplicar fragmentos. La aplicación informa el error y
termina con código distinto de cero.

## Tecnologías

| Tecnología | Uso |
|---|---|
| <img src="https://cdn.simpleicons.org/python" width="22" alt="Python"> **Python 3.12+** y `asyncio` | Corrutinas, generadores asíncronos, tiempos límite y reintentos. |
| <img src="https://upload.wikimedia.org/wikipedia/commons/0/04/ChatGPT_logo.svg" width="22" alt="OpenAI"> **OpenAI SDK** | `AsyncOpenAI` para generación y streaming de OpenAI. |
| <img src="https://img.shields.io/badge/-D97757?style=flat-square&amp;logo=anthropic&amp;logoColor=white" alt="Anthropic"> **Anthropic SDK** | `AsyncAnthropic` para generación y streaming de Anthropic. |
| <img src="https://cdn.simpleicons.org/pydantic" width="22" alt="Pydantic"> **Pydantic** | Validación de mensajes, parámetros y respuestas normalizadas. |
| <img src="https://cdn.simpleicons.org/dotenv" width="22" alt="dotenv"> **python-dotenv** | Lectura local de la configuración desde `.env`. |
| <img src="https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcSQdiz96h0XuY7S-X6eKEGWS778Zcwsvfppu6rsslLjcQ&amp;s=10" width="22" alt="unittest"> **unittest** | Pruebas automáticas sin llamadas a proveedores reales. |

## Instalación

Se necesita Python 3.12 o superior. La consigna usa 3.12; esta implementación
se probó localmente con Python 3.15.2, no con 3.12. Las dependencias se
instalan en un entorno virtual propio.

En un clon nuevo, creá el entorno virtual y el archivo `.env` a partir de la
plantilla. El `.env` no se incluye en el repositorio.

**Windows (PowerShell):**

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

**macOS/Linux:**

```bash
python3 --version
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

## Activar el entorno virtual

Antes de ejecutar el proyecto, activá el entorno desde su carpeta:

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
source .venv/bin/activate
```

Vas a ver `(.venv)` al comienzo de la terminal. Cuando termines de trabajar,
podés desactivarlo con `deactivate`.

## Primera ejecución: mock

Verificá que el `.env` contenga `LLM_PROVIDER=mock`; no hacen falta API keys.
Desde la carpeta del proyecto:

```powershell
python main.py
```

El programa hace la pregunta «¿Qué es la entropía?» y muestra una respuesta
fija: primero completa y luego de a fragmentos. Es una simulación, no una
consulta a un modelo real.

```text
--- Respuesta completa ---
[mock] La entropía mide la dispersión de la energía y la cantidad de estados posibles de un sistema.

--- Streaming ---
La entropía mide la dispersión de la energía y la cantidad de estados posibles de un sistema.
```

## Configuración de proveedores reales

Cuando quieras probar una API real, editá **localmente** el `.env`:

| Variable | Descripción |
|---|---|
| `LLM_PROVIDER` | `mock`, `openai` o `anthropic`. |
| `OPENAI_API_KEY` | Clave de OpenAI; necesaria solo para `openai`. |
| `OPENAI_MODEL` | Identificador del modelo de OpenAI. |
| `ANTHROPIC_API_KEY` | Clave de Anthropic; necesaria solo para `anthropic`. |
| `ANTHROPIC_MODEL` | Identificador del modelo de Anthropic. |

Elegí un proveedor, completá su clave y verificá que el identificador de modelo
exista y esté habilitado en tu cuenta. Los nombres de ejemplo provienen del
material de clase y pueden cambiar. Volvé a ejecutar `main.py`: con un proveedor
real se realizan **dos llamadas pagas**, una normal y otra de streaming.

El `.env` se busca en la raíz del proyecto, incluso si ejecutás desde otra carpeta.
Las variables ya definidas en el entorno tienen prioridad sobre el archivo. El
`.env` está ignorado por Git: no lo subas ni compartas tus claves.

La temperatura es opcional: por defecto no se envía, ya que el soporte depende
del modelo. Si la configurás en `ModelConfig`, se valida entre 0 y 2 y se envía
al proveedor; un modelo concreto puede aceptar un rango menor o rechazarla.
`max_tokens` debe ser positivo. En OpenAI se utiliza
`max_completion_tokens`, que puede incluir tokens de razonamiento.

## Ejemplos con proveedores reales

Estos son ejemplos de ejecuciones reales. Las respuestas pueden variar entre
ejecuciones y entre los modos normal y streaming, porque son solicitudes
independientes.

### OpenAI

Con `LLM_PROVIDER=openai` en el `.env` y el entorno virtual activado:

```powershell
python main.py
```

```text
--- Respuesta completa ---
[openai] La entropía es una magnitud física que mide cuántas configuraciones microscópicas pueden corresponder a un mismo estado macroscópico de un sistema. Según la segunda ley de la termodinámica, en un sistema aislado la entropía tiende a no disminuir.

--- Streaming ---
La entropía es una magnitud física que mide cuántas configuraciones microscópicas pueden corresponder a un mismo estado macroscópico. En un sistema aislado, tiende a aumentar con el tiempo, por lo que la energía se dispersa y los procesos espontáneos avanzan hacia estados más probables.
```

### Anthropic

Con `LLM_PROVIDER=anthropic` en el `.env` y el entorno virtual activado:

```powershell
python main.py
```

```text
--- Respuesta completa ---
[anthropic] La entropía es una magnitud termodinámica que mide el grado de desorden o de distribución de energía en un sistema, y cuantifica cuántos microestados posibles son compatibles con su estado macroscópico. Según la segunda ley de la termodinámica, la entropía de un sistema aislado tiende a aumentar con el tiempo, lo que explica por qué los procesos naturales tienen una dirección preferida.

--- Streaming ---
La entropía es una magnitud termodinámica que mide el grado de desorden o, más precisamente, la cantidad de microestados posibles compatibles con el estado macroscópico de un sistema. Según la segunda ley de la termodinámica, la entropía de un sistema aislado tiende a aumentar con el tiempo, lo que explica por qué los procesos naturales ocurren en una dirección determinada.
```

## Pruebas automatizadas

Las pruebas unitarias y de integración con los SDK usan respuestas y errores
simulados; no necesitan claves ni realizan llamadas a las API:

```powershell
python -m unittest discover -s tests -v
```

Cubren validación, selección de proveedor, formato de solicitudes, generación y
streaming simulados, reintentos y errores. Los SDK también se prueban mediante
transportes HTTP simulados. Pasar las pruebas no garantiza que una cuenta,
clave o modelo real esté habilitado.

## Estructura

```text
main.py                Demostración normal y streaming
llm_client/
  __init__.py
  base.py              Contrato de clientes y error de respuesta
  schemas.py           Mensajes, parámetros y respuesta con Pydantic
  manager.py           Configuración, selección y reintentos
  providers/
    __init__.py
    mock.py            Respuesta fija sin red
    openai.py          Adaptador asíncrono de OpenAI
    anthropic.py       Adaptador asíncrono de Anthropic
tests/                 Pruebas sin API reales
requirements.txt       Dependencias
.env.example           Plantilla sin claves
CONSIGNA.md            Consigna y rúbrica
```
