from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Union


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class TextPart:
    text: str


@dataclass
class ToolCallPart:
    name: str
    args: Dict[str, Any]


@dataclass
class ToolResultPart:
    name: str
    result: Any


ChatPart = Union[TextPart, ToolCallPart, ToolResultPart]


@dataclass
class ChatMessage:
    role: Union[Role, str]
    parts: List[ChatPart] = field(default_factory=list)
    timestamp: datetime = field(default_factory=utc_now)

    def __init__(
        self,
        role: Union[Role, str],
        content: Optional[str] = None,
        parts: Optional[List[ChatPart]] = None,
        timestamp: Optional[datetime] = None,
    ):
        self.role = Role(role) if isinstance(role, str) and role in [r.value for r in Role] else role
        if parts is not None:
            self.parts = parts
        elif content is not None:
            self.parts = [TextPart(text=content)]
        else:
            self.parts = []
        self.timestamp = timestamp or utc_now()

    @property
    def content(self) -> str:
        return "".join(part.text for part in self.parts if isinstance(part, TextPart))


@dataclass
class AgentTelemetry:
    """Métricas acumuladas del turno del agente principal.

    Los tokens suman `usage_metadata` de todas las iteraciones LLM del loop
    de tool-calling; `tool_calls_count` cuenta las `function_call` emitidas
    por el modelo (no las tools declaradas). `iterations` es el número de
    roundtrips al modelo dentro del turno.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tool_calls_count: int = 0
    iterations: int = 0


@dataclass
class AgentResponse:
    """Resultado de un turno del agente principal.

    `chunks` viene poblado cuando el agente invoca la tool de RAG y quiere
    exponer los fragmentos recuperados para que el output guardrail pueda
    verificar el grounding. Si es `None` o vacío, el guardrail de salida no
    se activa.
    """

    text: str
    chunks: Optional[List[str]] = None
    telemetry: AgentTelemetry = field(default_factory=AgentTelemetry)


@dataclass
class ChatSession:
    session_id: str
    messages: List[ChatMessage] = field(default_factory=list)
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    def add_message(
        self,
        role: Union[Role, str],
        content: Optional[str] = None,
        parts: Optional[List[ChatPart]] = None,
    ) -> ChatMessage:
        msg = ChatMessage(role=role, content=content, parts=parts)
        self.messages.append(msg)
        self.updated_at = utc_now()
        return msg
