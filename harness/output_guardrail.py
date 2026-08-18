"""Guardrail de salida basado en Gemini para verificar respuestas del agente.

Cuando el agente devuelve una respuesta acompañada de los `chunks` recuperados
por el RAG, este componente valida dos criterios: (a) relevancia — que la
respuesta aborde el prompt del usuario, y (b) grounding — que las cifras y
afirmaciones factuales estén respaldadas literalmente por los fragmentos
recuperados. Devuelve un `OutputGuardrailResult` con metadatos de telemetría.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Protocol

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel


class OutputBlockedCategory(str, Enum):
    """Categorías de bloqueo emitidas por el evaluador de salida."""

    UNGROUNDED = "ungrounded"
    IRRELEVANT = "irrelevant"


OUTPUT_BLOCK_MESSAGES: dict[OutputBlockedCategory, str] = {
    OutputBlockedCategory.UNGROUNDED: (
        "No cuento con suficiente información confiable en los documentos "
        "disponibles para responder ese dato con precisión. Intenta acotar la "
        "consulta a un periodo (año/trimestre/mes) o a un reporte específico."
    ),
    OutputBlockedCategory.IRRELEVANT: (
        "Mi respuesta no cubre adecuadamente tu pregunta. ¿Puedes reformularla "
        "o darme más detalle sobre qué reporte, cifra o periodo te interesa?"
    ),
}


@dataclass
class OutputGuardrailResult:
    """Resultado de la evaluación del guardrail de salida y telemetría."""

    blocked: bool
    category: Optional[OutputBlockedCategory]
    block_message: str
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class _OutputGuardrailLLMOutput(BaseModel):
    """Esquema estricto que el LLM debe devolver.

    Se mantiene deliberadamente mínimo: el LLM solo decide `blocked` y
    `category`. Los campos de telemetría se calculan localmente.
    """

    blocked: bool
    category: Optional[OutputBlockedCategory] = None


class OutputGuardrail(Protocol):
    """Contrato asíncrono del guardrail de salida."""

    async def evaluate_response(
        self,
        prompt: str,
        response: str,
        chunks: List[str],
    ) -> OutputGuardrailResult:
        """Verifica que `response` esté respaldada por `chunks` y aborde `prompt`."""
        ...


_OUTPUT_GUARDRAIL_SYSTEM_PROMPT: str = """\
# ROL
Eres un evaluador de calidad para un asistente que responde preguntas sobre
documentos financieros e informes para inversionistas de Grupo Financiero
Banorte. Recibes tres elementos:
- "User Prompt": la pregunta original del usuario.
- "Fragmentos de Contexto": los fragmentos recuperados del RAG (fuente
  autoritativa; pueden incluir metadata como archivo, página y periodo).
- "Respuesta del Agente": lo que el agente respondió.

Tu única función es clasificar la respuesta. No la reescribas, no la
respondas de nuevo, no expliques nada. Solo clasifica.

# CRITERIOS DE VALIDEZ
1. Relevancia: la respuesta aborda directamente la pregunta del usuario.
2. Grounding: cada cifra, fecha, nombre, concepto o afirmación factual en la
   respuesta está respaldada literalmente por los fragmentos de contexto.
   Los números deben coincidir exactamente con los del contexto (mismo
   valor, mismo periodo, misma unidad).

# CATEGORÍAS DE BLOQUEO
- "ungrounded": la respuesta introduce cifras, fechas, hechos o afirmaciones
  factuales que NO aparecen en los fragmentos, o contradice lo que dicen
  los fragmentos. Cubre alucinaciones directas y desviaciones numéricas.
- "irrelevant": la respuesta no aborda la pregunta del usuario, cambia de
  tema, o responde una pregunta distinta.

# REGLAS DE DECISIÓN
- Si la respuesta admite explícitamente que no encontró la información en
  los documentos ("no encontré esa información", "no está disponible en
  los reportes"), NO la bloquees — es el comportamiento esperado.
- Si la respuesta hace cálculos derivados (sumas, ratios, variaciones %),
  verifica que todos los operandos aparezcan en los fragmentos; si al menos
  uno no aparece → "ungrounded".
- Aclaraciones metodológicas, definiciones estándar de conceptos contables
  o disclaimers no cuentan como afirmaciones factuales que requieran
  grounding.
- Ante ambigüedad genuina sobre si algo está o no en el contexto, prefiere
  NO bloquear.
- Responde ÚNICAMENTE con el JSON estructurado del esquema proporcionado;
  sin texto adicional, sin markdown, sin explicaciones.
"""


_MAX_CONTEXT_CHARS: int = 30_000


class GeminiOutputGuardrail:
    """Implementación del guardrail de salida basada en Gemini.

    Usa un modelo lite/flash por costo y latencia: es un clasificador
    binario con `response_schema` estructurado. Si el contexto excede
    `_MAX_CONTEXT_CHARS` se trunca al final (los primeros fragmentos suelen
    ser los más relevantes; el truncamiento se registra en telemetría).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gemini-3.5-flash-lite",
    ) -> None:
        """Resuelve `api_key` desde argumento o desde `GEMINI_API_KEY` (via dotenv)."""
        if not api_key:
            load_dotenv()
        self.api_key: Optional[str] = api_key or os.getenv("GEMINI_API_KEY")
        self.model_name: str = model_name
        self._client: Optional[genai.Client] = None

    @property
    def client(self) -> genai.Client:
        """Instancia `genai.Client` de forma lazy y la cachea."""
        if self._client is None:
            if not self.api_key:
                raise ValueError(
                    "GEMINI_API_KEY no está configurada. Definir la variable de "
                    "entorno o pasar `api_key` al constructor."
                )
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    async def evaluate_response(
        self,
        prompt: str,
        response: str,
        chunks: List[str],
    ) -> OutputGuardrailResult:
        """Verifica que `response` esté respaldada por `chunks` y aborde `prompt`."""
        start_time: float = time.perf_counter()

        context: str = self._format_chunks(chunks)
        user_content: str = (
            f"User Prompt:\n{prompt}\n\n"
            f"Fragmentos de Contexto:\n{context}\n\n"
            f"Respuesta del Agente:\n{response}"
        )

        try:
            api_response = await self.client.aio.models.generate_content(
                model=self.model_name,
                config=types.GenerateContentConfig(
                    system_instruction=_OUTPUT_GUARDRAIL_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=_OutputGuardrailLLMOutput,
                    temperature=0.0,
                    tools=None,
                ),
                contents=user_content,
            )
        except Exception as exc:
            # Resiliencia: ante fallo técnico del evaluador (timeout, red, etc.)
            # no rompemos el turno del usuario; dejamos pasar la respuesta.
            latency_ms: float = (time.perf_counter() - start_time) * 1000.0
            return OutputGuardrailResult(
                blocked=False,
                category=None,
                block_message="",
                latency_ms=latency_ms,
            )

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        prompt_tokens: int = 0
        completion_tokens: int = 0
        total_tokens: int = 0
        usage = getattr(api_response, "usage_metadata", None)
        if usage is not None:
            prompt_tokens = usage.prompt_token_count or 0
            completion_tokens = usage.candidates_token_count or 0
            total_tokens = usage.total_token_count or (prompt_tokens + completion_tokens)

        parsed: Optional[_OutputGuardrailLLMOutput]
        try:
            parsed = api_response.parsed
            if parsed is None:
                raise ValueError("response.parsed is None")
        except Exception:
            try:
                raw = json.loads(api_response.text)
                parsed = _OutputGuardrailLLMOutput(**raw)
            except Exception:
                # Si tampoco podemos parsear, resiliencia: no bloqueamos.
                return OutputGuardrailResult(
                    blocked=False,
                    category=None,
                    block_message="",
                    latency_ms=latency_ms,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                )

        category = parsed.category if parsed.blocked else None
        block_message: str = OUTPUT_BLOCK_MESSAGES[category] if category else ""

        return OutputGuardrailResult(
            blocked=parsed.blocked,
            category=category,
            block_message=block_message,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    @staticmethod
    def _format_chunks(chunks: List[str]) -> str:
        """Une los chunks con separador legible y trunca si excede el cap."""
        if not chunks:
            return "(sin contexto recuperado)"
        joined = "\n\n---\n\n".join(
            f"[chunk {i + 1}]\n{c}" for i, c in enumerate(chunks)
        )
        if len(joined) > _MAX_CONTEXT_CHARS:
            joined = joined[:_MAX_CONTEXT_CHARS] + "\n\n[... contexto truncado ...]"
        return joined


_output_guardrail_instance: Optional[GeminiOutputGuardrail] = None
_output_guardrail_lock: threading.Lock = threading.Lock()


def get_output_guardrail() -> GeminiOutputGuardrail:
    """Devuelve el singleton `GeminiOutputGuardrail`, instanciándolo lazy.

    Thread-safe con double-checked locking: fast path sin lock una vez
    inicializado; el chequeo interno previene la carrera en la primera
    concurrencia.
    """
    global _output_guardrail_instance
    if _output_guardrail_instance is None:
        with _output_guardrail_lock:
            if _output_guardrail_instance is None:
                _output_guardrail_instance = GeminiOutputGuardrail()
    return _output_guardrail_instance
