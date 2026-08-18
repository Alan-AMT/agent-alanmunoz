"""Retrieval layer del harness RAG.

Provee `PineconeRetrieverTool`: una tool que el agente Gemini puede invocar
para hacer búsqueda semántica sobre el índice Pinecone `reto-banorte`, con
filtros opcionales por metadata (`año`, `trimestre`, `mes`, `doc_type`).

La misma instancia se puede invocar múltiples veces por turno (el agente
puede descomponer preguntas comparativas en varias llamadas). Los chunks
recuperados se devuelven estructurados para que el llamador (el agente) los
pueda pasar al output guardrail y verificar grounding.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional, Protocol

from dotenv import load_dotenv
from google.genai import types
from llama_index.core import VectorStoreIndex
from llama_index.core.vector_stores import (
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone

from rag.config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EMBEDDING_TASK_TYPE_QUERY,
    INDEX_NAME,
)

logger = logging.getLogger(__name__)


# Env vars de la shell que redirigen google-genai a un AI Gateway (bueno para
# chat, malo para embeddings porque el gateway no permite modelos de embedding).
# Se pop-ean temporalmente al construir el embed client para hablar directo
# con generativelanguage.googleapis.com.
_GENAI_GATEWAY_ENV_VARS: tuple[str, ...] = (
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GEMINI_CLI_CUSTOM_HEADERS",
)


@contextlib.contextmanager
def _isolated_google_genai_env() -> Iterator[None]:
    """Remueve temporalmente vars de AI Gateway para que el cliente genai
    hable directo con la API pública de Google.

    Restaura las vars al salir para no afectar a otros clientes en el proceso
    (por ejemplo, el `GeminiAgent` principal que sí necesita el gateway).
    """
    saved: dict[str, str] = {}
    for k in _GENAI_GATEWAY_ENV_VARS:
        if k in os.environ:
            saved[k] = os.environ.pop(k)
    try:
        yield
    finally:
        for k, v in saved.items():
            os.environ[k] = v


@dataclass
class RetrievedChunk:
    """Fragmento devuelto por la tool de RAG, con metadata para citar."""

    text: str
    source: str
    page: Optional[int] = None
    doc_type: Optional[str] = None
    año: Optional[int] = None
    trimestre: Optional[int] = None
    mes: Optional[int] = None
    score: Optional[float] = None


@dataclass
class RetrieveResult:
    """Resultado agregado de una invocación a la tool.

    `formatted` es lo que se le entrega al LLM como contexto en el turno
    actual; `chunks` es la lista estructurada que el `GeminiAgent` acumula
    para pasar al output guardrail.
    """

    query: str
    filters_applied: dict[str, Any]
    chunks: list[RetrievedChunk] = field(default_factory=list)
    formatted: str = ""


class Retriever(Protocol):
    """Contrato mínimo — cualquier objeto con `retrieve(query, **filters)`."""

    async def retrieve(
        self,
        query: str,
        año: Optional[int] = None,
        trimestre: Optional[int] = None,
        mes: Optional[int] = None,
        doc_type: Optional[str] = None,
    ) -> RetrieveResult:
        ...


class PineconeRetrieverTool:
    """Tool RAG sobre índice Pinecone con embeddings Gemini (task=RETRIEVAL_QUERY).

    Uso desde el agente:
        tool = get_retriever_tool()
        result = await tool.retrieve(query="ROE 2025", año=2025, trimestre=1)
        # result.chunks -> list[RetrievedChunk] con texto + fuentes
        # result.formatted -> string listo para pasar al LLM

    El agente puede invocarla varias veces por turno para descomponer preguntas
    comparativas (ej. Q1 2024 vs Q1 2025), acumulando los chunks entre llamadas.
    """

    name: str = "search_banorte_financial_data"

    description: str = (
        "Búsqueda semántica (RAG) sobre el corpus documental de Grupo Financiero Banorte "
        "indexado en Pinecone. Devuelve fragmentos relevantes junto con su fuente "
        "(archivo, página, tipo de documento y periodo). "
        "\n\n"
        "Contenido indexado: informes anuales integrados (2024, 2025), reportes de resultados "
        "trimestrales (1T–4T de 2024, 2025, 2026), estados financieros consolidados anuales, "
        "estados de situación financiera trimestrales, balances mensuales (marzo/junio/septiembre "
        "de 2024, 2025 y 2026 según disponibilidad) y reporte CNBV 2024. "
        "\n\n"
        "Los fragmentos incluyen NIM, utilidad neta, ROE, ROA, ICAP, índice de morosidad, "
        "ingresos por línea de negocio (banca minorista, comercial, corporativa, seguros, "
        "pensiones, Afore), transcripciones de earnings calls, guidance directivo y factores de riesgo. "
        "\n\n"
        "Puedes (y debes cuando aplique) INVOCAR ESTA TOOL VARIAS VECES EN UN TURNO: por ejemplo, "
        "para una comparativa entre trimestres o entre años, haz una llamada por periodo y "
        "combina los resultados en tu respuesta final. "
        "\n\n"
        "Filtra por metadata cuando la pregunta lo especifique — reduce drásticamente el ruido: "
        "'utilidad neta 1T25' => `año=2025, trimestre=1`; 'balance mensual junio 2024' => "
        "`año=2024, mes=6, doc_type=\"balance_mensual\"`; 'reporte anual 2025' => "
        "`año=2025, doc_type=\"informe_anual\"`."
    )

    # Tipos de documento válidos (los mismos que emite rag/metadata.py).
    ALLOWED_DOC_TYPES: tuple[str, ...] = (
        "reporte_trimestral",
        "informe_anual",
        "reporte_anual",
        "estados_financieros_anual",
        "estado_situacion_financiera_trimestral",
        "balance_mensual",
        "reporte_cnbv",
    )

    def __init__(
        self,
        index_name: str = INDEX_NAME,
        dimension: int = EMBEDDING_DIM,
        embedding_model_name: str = EMBEDDING_MODEL,
        top_k: int = 5,
        embeddings_api_key: Optional[str] = None,
        pinecone_api_key: Optional[str] = None,
    ) -> None:
        load_dotenv(override=True)
        self.index_name: str = index_name
        self.dimension: int = dimension
        self.embedding_model_name: str = embedding_model_name
        self.top_k: int = top_k
        # La key dedicada a embeddings tiene permiso sobre `gemini-embedding-001`,
        # la GEMINI_API_KEY del gateway no.
        self.embeddings_api_key: Optional[str] = (
            embeddings_api_key
            or os.getenv("EMBEDDINGS_KEY")
            or os.getenv("GEMINI_API_KEY")
        )
        self.pinecone_api_key: Optional[str] = (
            pinecone_api_key
            or os.getenv("PINECONE_KEY")
            or os.getenv("PINECONE_API_KEY")
        )
        self._index: Optional[VectorStoreIndex] = None
        self._embed_model: Optional[GoogleGenAIEmbedding] = None

    # ----- Function declaration para el SDK de google-genai -----

    @property
    def function_declaration(self) -> types.FunctionDeclaration:
        """Declaración de la tool que se pasa a `types.Tool(function_declarations=[...])`."""
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Consulta en lenguaje natural sobre la información financiera de Banorte. "
                            "Formula la consulta con los términos técnicos del dominio y del periodo "
                            "de interés (ej. 'utilidad neta y ROE consolidados', 'margen de interés neto "
                            "NIM banca comercial', 'índice de morosidad cartera crediticia', 'comentarios "
                            "de la directiva sobre guidance', 'ICAP índice de capitalización'). "
                            "Sé específico: reproduce en la query los nombres de cuentas/indicadores que "
                            "aparecen en los reportes para maximizar similitud semántica."
                        ),
                    ),
                    "año": types.Schema(
                        type=types.Type.INTEGER,
                        description=(
                            "Año del documento a filtrar, en formato YYYY (ej. 2024, 2025, 2026). "
                            "OPCIONAL — omítelo si la pregunta no acota el año o si quieres traer "
                            "contexto de múltiples años. Rango disponible: 2024–2026."
                        ),
                    ),
                    "trimestre": types.Schema(
                        type=types.Type.INTEGER,
                        description=(
                            "Trimestre del documento (1, 2, 3 o 4). OPCIONAL. Aplicable a reportes "
                            "trimestrales (`reporte_trimestral`), estados de situación financiera "
                            "trimestrales (`estado_situacion_financiera_trimestral`) y balances "
                            "mensuales (para los que se derivó automáticamente: marzo→1, junio→2, "
                            "septiembre→3, diciembre→4). Ejemplo: 'resultados del 1T25' => "
                            "año=2025, trimestre=1."
                        ),
                    ),
                    "mes": types.Schema(
                        type=types.Type.INTEGER,
                        description=(
                            "Mes del documento (1–12). OPCIONAL. Solo aplica a balances mensuales "
                            "(`doc_type=\"balance_mensual\"`). Datos indexados: 3 (marzo), "
                            "6 (junio) y 9 (septiembre) según año."
                        ),
                    ),
                    "doc_type": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Tipo de documento a filtrar. OPCIONAL. Valores válidos: "
                            "`reporte_trimestral` (reportes de resultados 1T-4T), "
                            "`informe_anual` (informe anual integrado / IA Banorte), "
                            "`reporte_anual` (Reporte Anual - Anexo N), "
                            "`estados_financieros_anual` (EEFF Grupo consolidado), "
                            "`estado_situacion_financiera_trimestral` (Estado de Situación Financiera trimestral), "
                            "`balance_mensual` (gfnorte_Mes_balance), "
                            "`reporte_cnbv` (Reporte CNBV)."
                        ),
                    ),
                },
                required=["query"],
            ),
        )

    # ----- Init lazy del índice / embed model -----

    def _lazy_init(self) -> VectorStoreIndex:
        if self._index is not None:
            return self._index
        if not self.embeddings_api_key:
            raise ValueError(
                "EMBEDDINGS_KEY (o GEMINI_API_KEY) no encontrada en las variables de entorno."
            )
        if not self.pinecone_api_key:
            raise ValueError("PINECONE_KEY / PINECONE_API_KEY no encontrada.")

        with _isolated_google_genai_env():
            self._embed_model = GoogleGenAIEmbedding(
                model_name=self.embedding_model_name,
                api_key=self.embeddings_api_key,
                embedding_config=types.EmbedContentConfig(
                    output_dimensionality=self.dimension,
                    task_type=EMBEDDING_TASK_TYPE_QUERY,
                ),
            )

        pc = Pinecone(api_key=self.pinecone_api_key)
        pinecone_index = pc.Index(self.index_name)
        vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
        self._index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=self._embed_model,
        )
        return self._index

    # ----- Filtros -----

    def _build_filters(
        self,
        año: Optional[int],
        trimestre: Optional[int],
        mes: Optional[int],
        doc_type: Optional[str],
    ) -> Optional[MetadataFilters]:
        filters: list[MetadataFilter] = []
        if año is not None:
            filters.append(MetadataFilter(key="año", value=int(año), operator=FilterOperator.EQ))
        if trimestre is not None:
            filters.append(MetadataFilter(key="trimestre", value=int(trimestre), operator=FilterOperator.EQ))
        if mes is not None:
            filters.append(MetadataFilter(key="mes", value=int(mes), operator=FilterOperator.EQ))
        if doc_type:
            filters.append(MetadataFilter(key="doc_type", value=str(doc_type), operator=FilterOperator.EQ))

        if not filters:
            return None
        return MetadataFilters(filters=filters, condition=FilterCondition.AND)

    # ----- Retrieval -----

    async def retrieve(
        self,
        query: str,
        año: Optional[int] = None,
        trimestre: Optional[int] = None,
        mes: Optional[int] = None,
        doc_type: Optional[str] = None,
    ) -> RetrieveResult:
        """Ejecuta búsqueda semántica con filtros opcionales por metadata."""
        query = (query or "").strip()
        applied: dict[str, Any] = {
            k: v
            for k, v in (
                ("año", año),
                ("trimestre", trimestre),
                ("mes", mes),
                ("doc_type", doc_type),
            )
            if v is not None
        }

        if not query:
            return RetrieveResult(
                query="",
                filters_applied=applied,
                chunks=[],
                formatted="[RAG] Consulta vacía; no se ejecutó la búsqueda.",
            )

        index = self._lazy_init()
        filters = self._build_filters(año=año, trimestre=trimestre, mes=mes, doc_type=doc_type)
        retriever = index.as_retriever(similarity_top_k=self.top_k, filters=filters)

        with _isolated_google_genai_env():
            nodes = await retriever.aretrieve(query)

        chunks: list[RetrievedChunk] = []
        for nws in nodes:
            md = nws.node.metadata or {}
            chunks.append(
                RetrievedChunk(
                    text=nws.node.get_content(),
                    source=str(md.get("file_name") or md.get("file_path") or "desconocido"),
                    page=md.get("page_number"),
                    doc_type=md.get("doc_type"),
                    año=md.get("año"),
                    trimestre=md.get("trimestre"),
                    mes=md.get("mes"),
                    score=float(nws.score) if nws.score is not None else None,
                )
            )

        formatted = self._format_chunks(query=query, filters_applied=applied, chunks=chunks)
        logger.info(
            "PineconeRetrieverTool.retrieve query=%r filters=%s -> %d chunks",
            query,
            applied,
            len(chunks),
        )
        return RetrieveResult(query=query, filters_applied=applied, chunks=chunks, formatted=formatted)

    @staticmethod
    def _format_chunks(
        query: str, filters_applied: dict[str, Any], chunks: list[RetrievedChunk]
    ) -> str:
        if not chunks:
            filter_str = f" con filtros {filters_applied}" if filters_applied else ""
            return (
                f"[RAG] Sin resultados para la consulta '{query}'{filter_str}. "
                "Sugerencia: relaja los filtros o reformula la consulta."
            )

        lines: list[str] = [
            f"[RAG] {len(chunks)} fragmentos recuperados para '{query}'"
            + (f" con filtros {filters_applied}" if filters_applied else "")
            + ":"
        ]
        for i, c in enumerate(chunks, start=1):
            meta_bits: list[str] = [f"fuente={c.source}"]
            if c.page is not None:
                meta_bits.append(f"p.{c.page}")
            if c.doc_type:
                meta_bits.append(f"doc_type={c.doc_type}")
            if c.año is not None:
                meta_bits.append(f"año={c.año}")
            if c.trimestre is not None:
                meta_bits.append(f"trimestre={c.trimestre}")
            if c.mes is not None:
                meta_bits.append(f"mes={c.mes}")
            if c.score is not None:
                meta_bits.append(f"score={c.score:.4f}")
            header = f"--- Fragmento {i} ({', '.join(meta_bits)}) ---"
            lines.append(header)
            lines.append(c.text)
        return "\n".join(lines)


# ----- Singleton para inyección desde el agente -----

_tool_instance: Optional[PineconeRetrieverTool] = None
_tool_lock: threading.Lock = threading.Lock()


def get_retriever_tool() -> PineconeRetrieverTool:
    """Singleton thread-safe del `PineconeRetrieverTool`.

    Se construye lazy en el primer uso; el índice y el embed model se
    materializan aún más tarde, dentro de la primera llamada a `retrieve()`.
    """
    global _tool_instance
    if _tool_instance is None:
        with _tool_lock:
            if _tool_instance is None:
                _tool_instance = PineconeRetrieverTool()
    return _tool_instance
