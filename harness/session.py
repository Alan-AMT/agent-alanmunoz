"""Puerto y adaptador en memoria para persistir sesiones de chat.

`ChatRepositoryPort` define el contrato asíncrono que el usecase depende;
`InMemoryChatRepository` lo satisface con un `dict` local al proceso.
`get_chat_repository()` expone una instancia singleton pensada para inyección
por dependencia de FastAPI.
"""

from __future__ import annotations

from typing import Optional, Protocol

from harness.models import ChatSession


class ChatRepositoryPort(Protocol):
    """Contrato de persistencia de sesiones de chat."""

    async def get_session(self, session_id: str) -> Optional[ChatSession]:
        """Devuelve la sesión con el ID dado o `None` si no existe."""
        ...

    async def save_session(self, session: ChatSession) -> None:
        """Guarda o reemplaza la sesión en el backend."""
        ...


class InMemoryChatRepository:
    """Adaptador de `ChatRepositoryPort` que mantiene sesiones en un `dict` local."""

    # TODO: reemplazar por RedisChatRepository para persistencia entre procesos.

    def __init__(self) -> None:
        """Inicializa el diccionario interno vacío."""
        self._data: dict[str, ChatSession] = {}

    async def get_session(self, session_id: str) -> Optional[ChatSession]:
        """Recupera una sesión por ID; `None` si no está registrada."""
        return self._data.get(session_id)

    async def save_session(self, session: ChatSession) -> None:
        """Persiste la sesión indexada por su `session_id`."""
        self._data[session.session_id] = session


_default_repository: ChatRepositoryPort = InMemoryChatRepository()


def get_chat_repository() -> ChatRepositoryPort:
    """Dependencia FastAPI: devuelve el repositorio singleton en memoria."""
    return _default_repository
