"""Rutas HTTP del harness de chat."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates

from api.schemas import ChatRequest, ChatResponse
from harness.input_guardrail import InputGuardrail, get_input_guardrail
from harness.output_guardrail import OutputGuardrail, get_output_guardrail
from harness.session import ChatRepositoryPort, get_chat_repository
from harness.usecase import SendChatMessageUseCase

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router: APIRouter = APIRouter(tags=["chat"])


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def chat_ui(request: Request) -> HTMLResponse:
    """Renderiza la interfaz de chat con Jinja2 + Tailwind."""
    return templates.TemplateResponse(
        request,
        "chat.html",
        {"title": "chat-harness"},
    )


@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest,
    chat_repository: ChatRepositoryPort = Depends(get_chat_repository),
    input_guardrail: InputGuardrail = Depends(get_input_guardrail),
    output_guardrail: OutputGuardrail = Depends(get_output_guardrail),
) -> ChatResponse:
    """Delega un turno de chat al `SendChatMessageUseCase`; sin lógica de negocio."""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")
    try:
        usecase = SendChatMessageUseCase(
            chat_repository=chat_repository,
            input_guardrail=input_guardrail,
            output_guardrail=output_guardrail,
        )
        return await usecase.execute(request)
    except HTTPException:
        raise
    except Exception:
        logger.exception("chat harness failed")
        raise HTTPException(status_code=500, detail="internal error")


@router.post("/chat/stream", include_in_schema=False)
async def chat_stream_endpoint(
    request: ChatRequest,
    chat_repository: ChatRepositoryPort = Depends(get_chat_repository),
    input_guardrail: InputGuardrail = Depends(get_input_guardrail),
    output_guardrail: OutputGuardrail = Depends(get_output_guardrail),
) -> StreamingResponse:
    """Endpoint SSE: emite eventos de stage y deltas de texto en tiempo real."""
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="message must not be empty")

    usecase = SendChatMessageUseCase(
        chat_repository=chat_repository,
        input_guardrail=input_guardrail,
        output_guardrail=output_guardrail,
    )

    async def event_stream() -> AsyncIterator[str]:
        try:
            async for event in usecase.execute_stream(request):
                payload = json.dumps(event, ensure_ascii=False, default=str)
                yield f"data: {payload}\n\n"
        except Exception:
            logger.exception("chat stream failed")
            payload = json.dumps({"type": "error", "message": "internal error"})
            yield f"data: {payload}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
