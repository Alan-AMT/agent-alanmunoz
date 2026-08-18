from datetime import datetime, timezone
from typing import List, Optional
from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ChatMessageSchema(BaseModel):
    role: str = Field(..., description="Rol del emisor: user, assistant, system o tool")
    content: str = Field(..., description="Texto legible del mensaje")
    timestamp: datetime = Field(default_factory=utc_now)


class TelemetrySchema(BaseModel):
    trace_id: str = Field(..., description="ID del rastreo de ejecución")
    total_tokens: int = Field(0, description="Tokens totales consumidos")
    prompt_tokens: int = Field(0, description="Tokens de prompt de entrada")
    completion_tokens: int = Field(0, description="Tokens de respuesta generados")
    latency_ms: float = Field(0.0, description="Latencia total de ejecución en ms")
    tools_called_count: int = Field(0, description="Cantidad de herramientas ejecutadas")
    guardrail_blocked: bool = Field(False, description="Si la consulta fue bloqueada")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Mensaje ingresado por el usuario")
    session_id: Optional[str] = Field(None, description="ID opcional para continuar conversación")


class ChatResponse(BaseModel):
    session_id: str = Field(..., description="ID único de la sesión activa")
    response: str = Field(..., description="Respuesta final del asistente")
    history: List[ChatMessageSchema] = Field(default_factory=list, description="Historial de conversación")
    telemetry: Optional[TelemetrySchema] = Field(None, description="Métricas de ejecución")
    timestamp: datetime = Field(default_factory=utc_now)
