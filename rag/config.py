"""Constantes reutilizables del pipeline RAG (ingesta y retriever)."""

from __future__ import annotations

INDEX_NAME = "reto-banorte"

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
EMBEDDING_TASK_TYPE_DOC = "RETRIEVAL_DOCUMENT"
EMBEDDING_TASK_TYPE_QUERY = "RETRIEVAL_QUERY"

CHUNK_SIZE = 1024
CHUNK_OVERLAP = 200

PINECONE_CLOUD = "aws"
PINECONE_REGION = "us-east-1"
PINECONE_METRIC = "cosine"
