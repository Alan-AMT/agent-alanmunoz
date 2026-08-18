"""Pipeline standalone de ingesta de PDFs → embeddings Gemini → Pinecone.

Uso:
    python -m rag.ingest

Requiere `GEMINI_API_KEY` y `PINECONE_KEY` en el `.env` de la raíz del proyecto.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import pypdf
from dotenv import load_dotenv
from google.genai import types
from llama_index.core import Document, Settings, StorageContext, VectorStoreIndex
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from rag.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EMBEDDING_TASK_TYPE_DOC,
    INDEX_NAME,
    PINECONE_CLOUD,
    PINECONE_METRIC,
    PINECONE_REGION,
)
from rag.metadata import parse_metadata


def load_pdf_documents(data_dir: Path) -> list[Document]:
    """Extrae texto página por página de los PDFs en `data_dir`.

    Cada página válida (texto no vacío) produce un `Document` con la metadata
    parseada del filename + `file_name`, `file_path`, `page_number`.
    """
    documents: list[Document] = []
    pdf_paths = sorted(data_dir.glob("*.pdf"))
    print(f"[*] Encontrados {len(pdf_paths)} archivos PDF en {data_dir}.")

    for pdf_path in pdf_paths:
        file_metadata = parse_metadata(pdf_path.name)
        reader = pypdf.PdfReader(str(pdf_path))
        page_count = 0
        for page_idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if not text:
                continue
            documents.append(
                Document(
                    text=text,
                    metadata={
                        **file_metadata,
                        "file_name": pdf_path.name,
                        "file_path": str(pdf_path),
                        "page_number": page_idx + 1,
                    },
                )
            )
            page_count += 1
        print(f"    - {pdf_path.name}: {page_count} páginas con texto -> metadata={file_metadata}")

    return documents


def create_pinecone_index_if_not_exists(
    pc: Pinecone,
    index_name: str = INDEX_NAME,
    dimension: int = EMBEDDING_DIM,
    metric: str = PINECONE_METRIC,
    cloud: str = PINECONE_CLOUD,
    region: str = PINECONE_REGION,
) -> None:
    """Crea el índice serverless en Pinecone si aún no existe."""
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    if index_name in existing_indexes:
        print(f"[✓] El índice '{index_name}' ya existe en Pinecone.")
        return

    print(f"[*] Creando índice '{index_name}' (dim={dimension}, metric={metric}, cloud={cloud}, region={region})...")
    pc.create_index(
        name=index_name,
        dimension=dimension,
        metric=metric,
        spec=ServerlessSpec(cloud=cloud, region=region),
    )
    while not pc.describe_index(index_name).status["ready"]:
        print("    Esperando que el índice esté listo...")
        time.sleep(2)
    print(f"[✓] Índice '{index_name}' creado y listo.")


def ingest_documents(
    data_dir: Path | str | None = None,
    index_name: str = INDEX_NAME,
    dimension: int = EMBEDDING_DIM,
    embedding_model_name: str = EMBEDDING_MODEL,
    clean_index: bool = True,
) -> VectorStoreIndex:
    """Ingesta end-to-end: lee PDFs, embeda y sube a Pinecone."""
    # override=True para que .env gane sobre variables ya presentes en la shell
    # (evita que un GEMINI_API_KEY del entorno enmascare EMBEDDINGS_KEY del .env).
    load_dotenv(override=True)

    # Limpiar vars de entorno que redirigen google-genai a un AI Gateway o a Vertex AI:
    # queremos hablar directo con generativelanguage.googleapis.com usando la API key.
    for k in ("GOOGLE_GEMINI_BASE_URL", "GOOGLE_GENAI_USE_VERTEXAI", "GEMINI_CLI_CUSTOM_HEADERS"):
        os.environ.pop(k, None)

    # Preferir EMBEDDINGS_KEY (dedicada a embeddings) sobre GEMINI_API_KEY (compartida con chat).
    gemini_api_key = os.getenv("EMBEDDINGS_KEY") or os.getenv("GEMINI_API_KEY")
    pinecone_api_key = os.getenv("PINECONE_KEY") or os.getenv("PINECONE_API_KEY")

    if not gemini_api_key:
        raise ValueError("EMBEDDINGS_KEY (o GEMINI_API_KEY como fallback) no encontrada en las variables de entorno.")
    if not pinecone_api_key:
        raise ValueError("PINECONE_KEY o PINECONE_API_KEY no encontrada en las variables de entorno.")

    if data_dir is None:
        data_dir = Path(__file__).resolve().parent.parent / "data"
    else:
        data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Directorio de datos no encontrado: {data_dir}")

    print(f"[*] Directorio de datos: {data_dir}")

    pc = Pinecone(api_key=pinecone_api_key)
    create_pinecone_index_if_not_exists(pc=pc, index_name=index_name, dimension=dimension)
    pinecone_index = pc.Index(index_name)

    if clean_index:
        try:
            print(f"[*] Limpiando vectores previos en el índice '{index_name}'...")
            pinecone_index.delete(delete_all=True)
            time.sleep(1)
        except Exception as e:
            print(f"[!] Advertencia al limpiar índice: {e}")

    print(
        f"[*] Configurando embeddings: {embedding_model_name} "
        f"(dim={dimension}, task_type={EMBEDDING_TASK_TYPE_DOC}, "
        f"chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP})..."
    )
    embed_model = GoogleGenAIEmbedding(
        model_name=embedding_model_name,
        api_key=gemini_api_key,
        embedding_config=types.EmbedContentConfig(
            output_dimensionality=dimension,
            task_type=EMBEDDING_TASK_TYPE_DOC,
        ),
        embed_batch_size=10,
        retries=6,
        retry_min_seconds=4.0,
        retry_max_seconds=30.0,
        retry_exponential_base=2.0,
    )
    Settings.embed_model = embed_model
    Settings.llm = None
    Settings.chunk_size = CHUNK_SIZE
    Settings.chunk_overlap = CHUNK_OVERLAP

    print(f"[*] Leyendo y extrayendo páginas PDF desde {data_dir}...")
    documents = load_pdf_documents(data_dir)
    print(f"[✓] {len(documents)} páginas con texto listo para indexar.")

    vector_store = PineconeVectorStore(pinecone_index=pinecone_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print(f"[*] Generando embeddings e indexando en Pinecone ('{index_name}')...")
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )

    time.sleep(2)
    stats = pinecone_index.describe_index_stats()
    total_vectors = getattr(stats, "total_vector_count", None)
    if total_vectors is None and isinstance(stats, dict):
        total_vectors = stats.get("total_vector_count", len(documents))
    print(f"[✓] Ingesta completada en '{index_name}'. Vectores registrados: {total_vectors}")
    return index


def main() -> None:
    try:
        ingest_documents()
    except Exception as e:
        print(f"[ERROR] Error durante la ingesta: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
