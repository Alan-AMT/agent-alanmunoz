"""Usecase orquestador del harness de chat.

Un turno: recuperar/crear sesión → input guardrail → si bloquea, responder con
el mensaje canónico; si no, llamar al `GeminiAgent`. Si el agente devuelve
chunks (contexto recuperado del RAG), correr el output guardrail para
verificar grounding; si bloquea, sustituir la respuesta por el mensaje de
fallback. Persistir el turno y devolver telemetría.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from typing import Any, AsyncIterator, Dict, Iterator, Optional

from api.schemas import (
    ChatMessageSchema,
    ChatRequest,
    ChatResponse,
    TelemetrySchema,
)
from harness.gemini_agent import get_agent
from harness.input_guardrail import (
    GuardrailResult,
    InputGuardrail,
    get_input_guardrail,
)
from harness.models import AgentResponse, ChatSession, Role
from harness.output_guardrail import (
    OutputGuardrail,
    OutputGuardrailResult,
    get_output_guardrail,
)
from harness.session import ChatRepositoryPort

logger = logging.getLogger(__name__)


_CHUNK_RE = re.compile(r"\S+\s*|\s+")
_CHUNK_DELAY_SECONDS: float = 0.015


def _iter_text_chunks(text: str) -> Iterator[str]:
    """Divide `text` en fragmentos palabra-por-palabra (con espacios) para streaming."""
    if not text:
        return
    for match in _CHUNK_RE.finditer(text):
        yield match.group(0)


class SendChatMessageUseCase:
    """Orquesta un turno de chat: input guard → LLM → output guard → persistencia."""

    def __init__(
        self,
        chat_repository: ChatRepositoryPort,
        input_guardrail: Optional[InputGuardrail] = None,
        output_guardrail: Optional[OutputGuardrail] = None,
    ) -> None:
        """Inyecta el repositorio (obligatorio) y ambos guardrails (default: singleton)."""
        self.chat_repository: ChatRepositoryPort = chat_repository
        self.input_guardrail: InputGuardrail = input_guardrail or get_input_guardrail()
        self.output_guardrail: OutputGuardrail = output_guardrail or get_output_guardrail()

    async def execute(self, request: ChatRequest) -> ChatResponse:
        """Ejecuta un turno y devuelve `ChatResponse` con historial y telemetría."""
        t0: float = time.perf_counter()
        trace_id: str = str(uuid.uuid4())

        try:
            # 1. Recuperar sesión existente o crear una nueva.
            session_id: str = request.session_id or str(uuid.uuid4())
            session: Optional[ChatSession] = await self.chat_repository.get_session(session_id)
            if session is None:
                session = ChatSession(session_id=session_id)

            # 2. Input guardrail.
            input_result: GuardrailResult = await self.input_guardrail.evaluate_prompt(
                request.message
            )

            output_result: Optional[OutputGuardrailResult] = None

            if input_result.blocked:
                # 3a. Bloqueado por input: usar el mensaje canónico.
                reply_text: str = input_result.block_message
            else:
                # 3b. Agente principal.
                agent_response: AgentResponse = await get_agent().generate_response(
                    prompt=request.message, session=session
                )
                reply_text = agent_response.text

                # 3c. Output guardrail: solo si el agente devolvió chunks.
                if agent_response.chunks:
                    output_result = await self.output_guardrail.evaluate_response(
                        prompt=request.message,
                        response=reply_text,
                        chunks=agent_response.chunks,
                    )
                    if output_result.blocked:
                        reply_text = output_result.block_message

            # 4. Registrar el turno (user + assistant) y persistir sesión.
            session.add_message(role=Role.USER, content=request.message)
            session.add_message(role=Role.ASSISTANT, content=reply_text)
            await self.chat_repository.save_session(session)

            # 5. Telemetría. Suma tokens de todas las etapas que efectivamente
            # corrieron: input guard (siempre), agente principal (si no fue
            # bloqueado) y output guard (si el agente devolvió chunks).
            prompt_tokens: int = input_result.prompt_tokens
            completion_tokens: int = input_result.completion_tokens
            total_tokens: int = input_result.total_tokens
            tools_called_count: int = 0

            if not input_result.blocked:
                agent_telemetry = agent_response.telemetry
                prompt_tokens += agent_telemetry.prompt_tokens
                completion_tokens += agent_telemetry.completion_tokens
                total_tokens += agent_telemetry.total_tokens
                tools_called_count = agent_telemetry.tool_calls_count

            if output_result is not None:
                prompt_tokens += output_result.prompt_tokens
                completion_tokens += output_result.completion_tokens
                total_tokens += output_result.total_tokens

            guardrail_blocked: bool = input_result.blocked or (
                output_result is not None and output_result.blocked
            )

            telemetry = TelemetrySchema(
                trace_id=trace_id,
                total_tokens=total_tokens,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                tools_called_count=tools_called_count,
                guardrail_blocked=guardrail_blocked,
            )

            # 6. Historial visible al cliente (solo user + assistant).
            visible_roles: tuple[Role, ...] = (Role.USER, Role.ASSISTANT)
            history: list[ChatMessageSchema] = [
                ChatMessageSchema(
                    role=m.role.value if isinstance(m.role, Role) else str(m.role),
                    content=m.content,
                    timestamp=m.timestamp,
                )
                for m in session.messages
                if m.role in visible_roles
            ]

            return ChatResponse(
                session_id=session.session_id,
                response=reply_text,
                history=history,
                telemetry=telemetry,
            )

        except Exception as exc:
            logger.exception("usecase failed trace_id=%s: %s", trace_id, exc)
            raise

    async def execute_stream(
        self, request: ChatRequest
    ) -> AsyncIterator[Dict[str, Any]]:
        """Ejecuta un turno emitiendo eventos de stage y deltas de texto.

        Emite un stream de dicts. El endpoint HTTP los serializa a SSE.
        Formato de eventos:
        - `{"type": "status", "stage": <str>, "label": <str|None>, ...}`
        - `{"type": "delta", "content": <str>}`
        - `{"type": "done", "session_id": <str>, "telemetry": {...}}`
        - `{"type": "error", "message": <str>}`
        """
        t0: float = time.perf_counter()
        trace_id: str = str(uuid.uuid4())

        try:
            session_id: str = request.session_id or str(uuid.uuid4())
            session: Optional[ChatSession] = await self.chat_repository.get_session(session_id)
            if session is None:
                session = ChatSession(session_id=session_id)

            # 1. Input guardrail.
            yield {
                "type": "status",
                "stage": "input_guardrail",
                "label": "Ejecutando input guardrail…",
            }
            input_result: GuardrailResult = await self.input_guardrail.evaluate_prompt(
                request.message
            )

            output_result: Optional[OutputGuardrailResult] = None
            agent_response: Optional[AgentResponse] = None

            if input_result.blocked:
                category_value = (
                    input_result.category.value if input_result.category else "unknown"
                )
                yield {
                    "type": "status",
                    "stage": "blocked_input",
                    "label": f"Consulta bloqueada por el input guardrail ({category_value})",
                }
                reply_text: str = input_result.block_message
            else:
                # 2. Agente principal — instrumentado con on_event → cola.
                yield {
                    "type": "status",
                    "stage": "agent",
                    "label": "Consultando al agente…",
                }
                events_queue: asyncio.Queue = asyncio.Queue()
                _DONE: str = "__done__"
                _ERROR: str = "__error__"

                async def on_agent_event(name: str, payload: Dict[str, Any]) -> None:
                    await events_queue.put((name, payload))

                async def _run_agent() -> None:
                    try:
                        result = await get_agent().generate_response(
                            prompt=request.message,
                            session=session,
                            on_event=on_agent_event,
                        )
                        await events_queue.put((_DONE, result))
                    except Exception as exc:  # noqa: BLE001
                        await events_queue.put((_ERROR, exc))

                agent_task: asyncio.Task = asyncio.create_task(_run_agent())
                try:
                    while True:
                        name, payload = await events_queue.get()
                        if name == _DONE:
                            agent_response = payload
                            break
                        if name == _ERROR:
                            raise payload
                        if name == "rag_start":
                            query: str = str(payload.get("query", "")).strip()
                            filters: Dict[str, Any] = payload.get("filters", {}) or {}
                            label: str = "El agente solicitó RAG"
                            if query:
                                snippet = query if len(query) <= 80 else query[:77] + "…"
                                label = f"El agente solicitó RAG: “{snippet}”"
                            yield {
                                "type": "status",
                                "stage": "rag",
                                "label": label,
                                "query": query,
                                "filters": filters,
                            }
                        elif name == "rag_done":
                            n: int = int(payload.get("chunks", 0))
                            yield {
                                "type": "status",
                                "stage": "rag_done",
                                "label": f"RAG devolvió {n} fragmento(s)",
                            }
                        elif name == "rag_error":
                            yield {
                                "type": "status",
                                "stage": "rag_error",
                                "label": "Error al consultar RAG",
                            }
                finally:
                    if not agent_task.done():
                        agent_task.cancel()
                        try:
                            await agent_task
                        except (asyncio.CancelledError, Exception):
                            pass

                assert agent_response is not None
                reply_text = agent_response.text

                # 3. Output guardrail (solo si el agente devolvió chunks).
                if agent_response.chunks:
                    yield {
                        "type": "status",
                        "stage": "output_guardrail",
                        "label": "Ejecutando output guardrail…",
                    }
                    output_result = await self.output_guardrail.evaluate_response(
                        prompt=request.message,
                        response=reply_text,
                        chunks=agent_response.chunks,
                    )
                    if output_result.blocked:
                        category_value = (
                            output_result.category.value
                            if output_result.category
                            else "unknown"
                        )
                        yield {
                            "type": "status",
                            "stage": "blocked_output",
                            "label": f"Respuesta bloqueada por el output guardrail ({category_value})",
                        }
                        reply_text = output_result.block_message

            # 4. Persistir el turno.
            session.add_message(role=Role.USER, content=request.message)
            session.add_message(role=Role.ASSISTANT, content=reply_text)
            await self.chat_repository.save_session(session)

            # 5. Emitir la respuesta por chunks.
            yield {"type": "status", "stage": "generating", "label": None}
            for chunk in _iter_text_chunks(reply_text):
                yield {"type": "delta", "content": chunk}
                await asyncio.sleep(_CHUNK_DELAY_SECONDS)

            # 6. Telemetría + done.
            prompt_tokens: int = input_result.prompt_tokens
            completion_tokens: int = input_result.completion_tokens
            total_tokens: int = input_result.total_tokens
            tools_called_count: int = 0
            if not input_result.blocked and agent_response is not None:
                at = agent_response.telemetry
                prompt_tokens += at.prompt_tokens
                completion_tokens += at.completion_tokens
                total_tokens += at.total_tokens
                tools_called_count = at.tool_calls_count
            if output_result is not None:
                prompt_tokens += output_result.prompt_tokens
                completion_tokens += output_result.completion_tokens
                total_tokens += output_result.total_tokens

            guardrail_blocked: bool = input_result.blocked or (
                output_result is not None and output_result.blocked
            )

            yield {
                "type": "done",
                "session_id": session.session_id,
                "telemetry": {
                    "trace_id": trace_id,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "tools_called_count": tools_called_count,
                    "guardrail_blocked": guardrail_blocked,
                },
            }
        except Exception as exc:
            logger.exception("stream usecase failed trace_id=%s: %s", trace_id, exc)
            yield {"type": "error", "message": "internal error"}
