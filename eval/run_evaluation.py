"""Pipeline de evaluación offline del RAG.

Uso:
    python -m eval.run_evaluation

El script NO toca el índice Pinecone `reto-banorte` de producción — construye
un `VectorStoreIndex` en memoria (SimpleVectorStore) para cada combinación
del sweep. Reutiliza `load_pdf_documents` de `rag/ingest.py` para no duplicar
la lógica de extracción y parsing de metadata.

Qué produce (en `eval/output/`):
    - qa_dataset.json          : preguntas sintéticas + manuales, con la
                                 metadata de tipo_de_pregunta y expected_context.
    - retrieval_sweep.csv      : una fila por combo (chunk_size, chunk_overlap,
                                 top_k) con hit_rate, mrr, precision@k.
    - generation_scores.csv    : faithfulness_score + relevancy_score para la
                                 mejor config del sweep.
    - manual_report.json       : detalle por pregunta manual (cross-lingual
                                 overlap, veredicto de trampa).
    - summary.txt              : resumen legible de la mejor config y hallazgos.

Ajusta los `SWEEP_*` y `SAMPLE_*` al inicio si necesitas acotar tiempo/cost.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

from dotenv import load_dotenv
from google.genai import types

from llama_index.core import Document, Settings, VectorStoreIndex
from llama_index.core.evaluation import (
    DatasetGenerator,
    FaithfulnessEvaluator,
    HitRate,
    MRR,
    RelevancyEvaluator,
    RetrieverEvaluator,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding

from eval.manual_questions import MANUAL_QUESTIONS, NO_INFO_MARKER
from rag.config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    EMBEDDING_TASK_TYPE_DOC,
    EMBEDDING_TASK_TYPE_QUERY,
)
from rag.ingest import load_pdf_documents

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("eval")

# ----------------------------------------------------------------------------
# Configuración (edita para acotar tiempo/costo).
# ----------------------------------------------------------------------------

# Modelos.
LLM_MODEL_NAME: str = "gemini-3.5-flash"

# Sweep de retrieval.
SWEEP_CHUNK_SIZES: tuple[int, ...] = (256, 512, 1024)
SWEEP_CHUNK_OVERLAPS: tuple[int, ...] = (20, 50)
SWEEP_TOP_KS: tuple[int, ...] = (3, 5, 10)

# Muestreo del corpus — el sweep completo con 24 PDFs y ~3800 páginas cuesta
# demasiado. Estos knobs acotan a un subset comparable.
DATA_DIR: Path = Path(__file__).resolve().parent.parent / "data"
MAX_PDFS_FOR_EVAL: int = 3
MAX_PAGES_PER_PDF: int = 20            # cap para no meter los PDFs de 1000+ pgs.
QUESTIONS_PER_CHUNK: int = 2           # 2–3 según requerimiento.
MAX_QGEN_CHUNKS: int = 15              # subsampleo de nodos para generar QA.
MAX_QUERIES_FOR_GEN_EVAL: int = 8      # Faithfulness/Relevancy es caro; sub-muestrea.

# Reintentos para llamadas al LLM.
MAX_LLM_RETRIES: int = 4
RETRY_BASE_DELAY_S: float = 2.0

# Semilla para muestreos reproducibles.
RANDOM_SEED: int = 42

# Salidas.
OUT_DIR: Path = Path(__file__).resolve().parent / "output"

# Env vars que redirigen `google-genai` a un AI Gateway; se aíslan solo para
# el cliente de embeddings (que necesita hablar directo con Google).
_GENAI_GATEWAY_ENV_VARS: tuple[str, ...] = (
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GEMINI_CLI_CUSTOM_HEADERS",
)


@contextlib.contextmanager
def _isolated_google_genai_env() -> Iterator[None]:
    """Remueve temporalmente vars del AI Gateway (idéntico al patrón de rag/retriever.py)."""
    saved: dict[str, str] = {}
    for k in _GENAI_GATEWAY_ENV_VARS:
        if k in os.environ:
            saved[k] = os.environ.pop(k)
    try:
        yield
    finally:
        for k, v in saved.items():
            os.environ[k] = v


# ----------------------------------------------------------------------------
# Retry helper.
# ----------------------------------------------------------------------------


async def with_retries(coro_factory, *, name: str, max_retries: int = MAX_LLM_RETRIES):
    """Ejecuta `coro_factory()` con backoff exponencial ante excepciones.

    `coro_factory` es un callable sin argumentos que devuelve un coroutine —
    lo llamamos en cada intento para que cada retry sea una llamada fresca.
    """
    last_exc: Optional[BaseException] = None
    for attempt in range(max_retries):
        try:
            return await coro_factory()
        except Exception as exc:
            last_exc = exc
            delay = RETRY_BASE_DELAY_S * (2 ** attempt)
            logger.warning(
                "retry %s attempt=%d/%d error=%s sleeping=%.1fs",
                name,
                attempt + 1,
                max_retries,
                exc,
                delay,
            )
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc


# ----------------------------------------------------------------------------
# Clientes LLM y embeddings.
# ----------------------------------------------------------------------------


def build_llm():
    """Construye el LLM de LlamaIndex apoyado en `llama_index.llms.google_genai`.

    El LLM se usa para: (a) generar preguntas sintéticas con `DatasetGenerator`,
    (b) contestar en `FaithfulnessEvaluator`/`RelevancyEvaluator`. Reusa la
    `GEMINI_API_KEY` (que sí permite chat en el AI Gateway).
    """
    from llama_index.llms.google_genai import GoogleGenAI  # import diferido

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY requerida para el LLM del evaluador.")
    return GoogleGenAI(model=LLM_MODEL_NAME, api_key=api_key, temperature=0.0)


def build_embed_model(task_type: str = EMBEDDING_TASK_TYPE_DOC) -> GoogleGenAIEmbedding:
    """Construye un embed model Gemini contra la API pública (no gateway).

    `task_type` diferencia ingesta (`RETRIEVAL_DOCUMENT`) de query
    (`RETRIEVAL_QUERY`). Igual que el retriever de producción.
    """
    api_key = os.getenv("EMBEDDINGS_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("EMBEDDINGS_KEY o GEMINI_API_KEY requerida para embeddings.")
    with _isolated_google_genai_env():
        return GoogleGenAIEmbedding(
            model_name=EMBEDDING_MODEL,
            api_key=api_key,
            embedding_config=types.EmbedContentConfig(
                output_dimensionality=EMBEDDING_DIM,
                task_type=task_type,
            ),
            embed_batch_size=10,
        )


# ----------------------------------------------------------------------------
# Corpus + chunking.
# ----------------------------------------------------------------------------


def load_corpus_sample() -> list[Document]:
    """Toma un subset determinista de PDFs y páginas para el eval."""
    docs = load_pdf_documents(DATA_DIR)
    # Orden estable → toma primer MAX_PDFS_FOR_EVAL archivos únicos.
    seen: dict[str, list[Document]] = {}
    for d in docs:
        seen.setdefault(d.metadata.get("file_name", ""), []).append(d)
    file_names = list(seen.keys())[:MAX_PDFS_FOR_EVAL]
    sampled: list[Document] = []
    for fn in file_names:
        sampled.extend(seen[fn][:MAX_PAGES_PER_PDF])
    logger.info(
        "corpus sample: %d PDFs, %d páginas totales", len(file_names), len(sampled)
    )
    return sampled


def build_nodes(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[TextNode]:
    """Chunkea `docs` con SentenceSplitter dados los parámetros."""
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    nodes = splitter.get_nodes_from_documents(docs)
    logger.info(
        "chunked docs -> %d nodes (chunk_size=%d overlap=%d)",
        len(nodes),
        chunk_size,
        chunk_overlap,
    )
    return nodes


def build_in_memory_index(
    nodes: list[TextNode], embed_model: GoogleGenAIEmbedding
) -> VectorStoreIndex:
    """Índice en memoria (SimpleVectorStore) — evita tocar Pinecone en el sweep."""
    Settings.embed_model = embed_model
    Settings.llm = None
    with _isolated_google_genai_env():
        return VectorStoreIndex(nodes=nodes, embed_model=embed_model, show_progress=False)


# ----------------------------------------------------------------------------
# Generación de dataset QA.
# ----------------------------------------------------------------------------


@dataclass
class SyntheticQA:
    """Q generada sintéticamente + node_id que la produjo (ground truth)."""

    query_id: str
    query: str
    relevant_node_ids: list[str] = field(default_factory=list)
    relevant_node_texts: list[str] = field(default_factory=list)
    relevant_node_metadata: list[dict[str, Any]] = field(default_factory=list)
    tipo_de_pregunta: str = "single-doc"


async def generate_synthetic_qa(
    nodes: list[TextNode], llm, sample_size: int, questions_per_chunk: int
) -> list[SyntheticQA]:
    """Genera N preguntas sintéticas usando `DatasetGenerator` sobre una muestra
    aleatoria (semilla fija) de nodos. Cada pregunta queda anclada al node_id
    del chunk que la generó, que sirve como ground truth para el retriever eval.
    """
    rng = random.Random(RANDOM_SEED)
    sampled = rng.sample(nodes, k=min(sample_size, len(nodes)))
    logger.info("generating QA from %d sampled nodes", len(sampled))

    generator = DatasetGenerator(
        nodes=sampled,
        llm=llm,
        num_questions_per_chunk=questions_per_chunk,
        show_progress=True,
    )

    # DatasetGenerator emite preguntas por chunk pero no expone el mapping
    # query → node_id públicamente. Iteramos por-nodo para preservarlo.
    qa_pairs: list[SyntheticQA] = []
    counter = 0
    for node in sampled:
        try:
            questions = await with_retries(
                lambda n=node: DatasetGenerator(
                    nodes=[n], llm=llm, num_questions_per_chunk=questions_per_chunk
                ).agenerate_questions_from_nodes(num=questions_per_chunk),
                name=f"gen-qa[{node.node_id}]",
            )
        except Exception as exc:
            logger.error("no se pudieron generar preguntas para node=%s: %s", node.node_id, exc)
            continue

        for q in questions:
            counter += 1
            qa_pairs.append(
                SyntheticQA(
                    query_id=f"syn-{counter:04d}",
                    query=q,
                    relevant_node_ids=[node.node_id],
                    relevant_node_texts=[node.get_content()],
                    relevant_node_metadata=[dict(node.metadata or {})],
                    tipo_de_pregunta="single-doc",
                )
            )

    logger.info("total synthetic queries: %d", len(qa_pairs))
    return qa_pairs


def merged_dataset_dict(
    synthetic: list[SyntheticQA], manual: list[dict[str, Any]]
) -> dict[str, Any]:
    """Ensambla el dataset final en un dict serializable a JSON.

    Estructura:
        {
          "synthetic": [{query_id, query, expected_chunk_ids, expected_context, tipo}],
          "manual":    [{query, tipo_de_pregunta, expected_answer, expected_context, lang}],
        }
    """
    syn_out = [
        {
            "query_id": s.query_id,
            "query": s.query,
            "expected_chunk_ids": s.relevant_node_ids,
            "expected_context": s.relevant_node_metadata,
            "tipo_de_pregunta": s.tipo_de_pregunta,
        }
        for s in synthetic
    ]
    man_out = [
        {
            "query": m.get("query", ""),
            "tipo_de_pregunta": m.get("tipo_de_pregunta", "single-doc"),
            "expected_answer": m.get("expected_answer", ""),
            "expected_context": m.get("expected_context", []),
            "lang": m.get("lang", "es"),
        }
        for m in manual
        if (m.get("query") or "").strip()  # ignora placeholders vacíos
    ]
    return {"synthetic": syn_out, "manual": man_out}


# ----------------------------------------------------------------------------
# Métricas de retrieval.
# ----------------------------------------------------------------------------


def _manual_precision_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    """Precision@k = |retrieved∩relevant| / k. Fallback si la métrica no está registrada."""
    if k <= 0:
        return 0.0
    top = retrieved_ids[:k]
    hits = sum(1 for rid in top if rid in expected_ids)
    return hits / k


async def evaluate_retrieval_for_config(
    retriever, synthetic_qa: list[SyntheticQA], top_k: int
) -> dict[str, float]:
    """Corre RetrieverEvaluator sobre `synthetic_qa` con hit_rate + mrr, y
    calcula precision@k manual como respaldo (funciona sin depender del nombre
    interno de la métrica en esta versión de LlamaIndex).
    """
    evaluator = RetrieverEvaluator(
        metrics=[HitRate(), MRR()],
        retriever=retriever,
    )

    hits: list[float] = []
    mrrs: list[float] = []
    precisions: list[float] = []

    for qa in synthetic_qa:
        try:
            result = await with_retries(
                lambda: evaluator.aevaluate(
                    query=qa.query,
                    expected_ids=qa.relevant_node_ids,
                    expected_texts=qa.relevant_node_texts,
                ),
                name=f"eval-retr[{qa.query_id}]",
            )
        except Exception as exc:
            logger.error("retriever eval failed qid=%s: %s", qa.query_id, exc)
            continue

        metrics = result.metric_dict
        hits.append(metrics.get("hit_rate").score if metrics.get("hit_rate") else 0.0)
        mrrs.append(metrics.get("mrr").score if metrics.get("mrr") else 0.0)
        precisions.append(
            _manual_precision_at_k(result.retrieved_ids, qa.relevant_node_ids, top_k)
        )

    return {
        "hit_rate": sum(hits) / len(hits) if hits else 0.0,
        "mrr": sum(mrrs) / len(mrrs) if mrrs else 0.0,
        f"precision@{top_k}": sum(precisions) / len(precisions) if precisions else 0.0,
        "n_queries": len(hits),
    }


# ----------------------------------------------------------------------------
# Faithfulness + Relevancy (sobre la mejor config).
# ----------------------------------------------------------------------------


async def evaluate_generation_for_best(
    index: VectorStoreIndex,
    llm,
    top_k: int,
    qa_sample: list[SyntheticQA],
) -> dict[str, float]:
    """Corre Faithfulness + Relevancy contra la mejor config.

    Usa `query_engine.aquery` (con LLM) para generar la respuesta, luego pasa
    la `Response` a los evaluadores. Se sub-muestrea a `MAX_QUERIES_FOR_GEN_EVAL`
    para no gastar demasiadas llamadas al LLM en el eval.
    """
    faith = FaithfulnessEvaluator(llm=llm)
    rel = RelevancyEvaluator(llm=llm)

    query_engine = index.as_query_engine(similarity_top_k=top_k, llm=llm)

    sample = qa_sample[:MAX_QUERIES_FOR_GEN_EVAL]
    faith_scores: list[float] = []
    rel_scores: list[float] = []

    for qa in sample:
        try:
            response = await with_retries(
                lambda: query_engine.aquery(qa.query),
                name=f"gen-answer[{qa.query_id}]",
            )
        except Exception as exc:
            logger.error("gen answer failed qid=%s: %s", qa.query_id, exc)
            continue

        try:
            f_result = await with_retries(
                lambda: faith.aevaluate_response(query=qa.query, response=response),
                name=f"faith[{qa.query_id}]",
            )
            faith_scores.append(1.0 if f_result.passing else 0.0)
        except Exception as exc:
            logger.error("faith eval failed qid=%s: %s", qa.query_id, exc)

        try:
            r_result = await with_retries(
                lambda: rel.aevaluate_response(query=qa.query, response=response),
                name=f"rel[{qa.query_id}]",
            )
            rel_scores.append(1.0 if r_result.passing else 0.0)
        except Exception as exc:
            logger.error("rel eval failed qid=%s: %s", qa.query_id, exc)

    return {
        "faithfulness_score": sum(faith_scores) / len(faith_scores) if faith_scores else 0.0,
        "relevancy_score": sum(rel_scores) / len(rel_scores) if rel_scores else 0.0,
        "n_queries_evaluated": max(len(faith_scores), len(rel_scores)),
    }


# ----------------------------------------------------------------------------
# Evaluación de preguntas manuales (cross-lingual + trampa).
# ----------------------------------------------------------------------------


NO_INFO_KEYWORDS: tuple[str, ...] = (
    "no encontr",
    "no dispong",
    "no tengo",
    "no aparec",
    "not available",
    "cannot find",
    "no information",
    "no data",
)


def _metadata_matches(chunk_md: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Un chunk hace match si su metadata satisface todos los campos de `expected`."""
    return all(chunk_md.get(k) == v for k, v in expected.items())


def _chunk_hits_expected(
    chunk_md: dict[str, Any], expected_ctxs: list[dict[str, Any]]
) -> bool:
    return any(_metadata_matches(chunk_md, e) for e in expected_ctxs)


async def evaluate_manual_questions(
    index: VectorStoreIndex, llm, top_k: int
) -> list[dict[str, Any]]:
    """Corre las preguntas manuales sobre el índice ganador.

    Reporte por-pregunta con:
        - retrieved_hit_by_metadata: % de chunks recuperados cuyo metadata hace
          match con AL MENOS UNO de los `expected_context`.
        - answer: respuesta generada por el LLM.
        - is_no_info: si la respuesta contiene marcador de "no tengo información"
          (evaluación de trampas).
        - answer_matches_expected: heurística de coincidencia textual con
          `expected_answer` (cuando aplique y no sea trampa).
    """
    retriever = index.as_retriever(similarity_top_k=top_k)
    query_engine = index.as_query_engine(similarity_top_k=top_k, llm=llm)

    per_lang_retrieved: dict[str, list[list[str]]] = {}
    reports: list[dict[str, Any]] = []

    for q in MANUAL_QUESTIONS:
        query = (q.get("query") or "").strip()
        if not query:
            continue
        expected_ctx = q.get("expected_context") or []
        tipo = q.get("tipo_de_pregunta", "single-doc")
        lang = q.get("lang", "es")

        try:
            nodes = await with_retries(
                lambda: retriever.aretrieve(query),
                name=f"manual-retrieve[{query[:40]}]",
            )
        except Exception as exc:
            logger.error("manual retrieve failed q=%r: %s", query, exc)
            nodes = []

        retrieved_ids = [n.node.node_id for n in nodes]
        per_lang_retrieved.setdefault(lang, []).append(retrieved_ids)

        hits = [
            _chunk_hits_expected(n.node.metadata or {}, expected_ctx) for n in nodes
        ]
        retrieved_hit_rate = (sum(hits) / len(hits)) if hits else 0.0

        try:
            resp = await with_retries(
                lambda: query_engine.aquery(query),
                name=f"manual-answer[{query[:40]}]",
            )
            answer_text = str(resp)
        except Exception as exc:
            logger.error("manual answer failed q=%r: %s", query, exc)
            answer_text = ""

        is_no_info = any(kw in answer_text.lower() for kw in NO_INFO_KEYWORDS)

        expected_answer = q.get("expected_answer", "")
        answer_matches_expected: Optional[bool] = None
        if tipo == "trampa":
            answer_matches_expected = is_no_info  # trampa: éxito si dijo no-info
        elif expected_answer and expected_answer != NO_INFO_MARKER:
            answer_matches_expected = expected_answer.lower() in answer_text.lower()

        reports.append(
            {
                "query": query,
                "lang": lang,
                "tipo_de_pregunta": tipo,
                "retrieved_chunk_ids": retrieved_ids,
                "retrieved_hit_rate_by_metadata": retrieved_hit_rate,
                "answer": answer_text,
                "is_no_info": is_no_info,
                "answer_matches_expected": answer_matches_expected,
            }
        )

    # Cross-lingual overlap: mismo índice de pregunta en es y en debería
    # solapar significativamente en top-k. Comparamos por posición ordinal
    # dentro de cada idioma (asume que las entradas están alineadas).
    es_lists = per_lang_retrieved.get("es", [])
    en_lists = per_lang_retrieved.get("en", [])
    overlaps: list[float] = []
    for es_ids, en_ids in zip(es_lists, en_lists):
        s_es, s_en = set(es_ids), set(en_ids)
        if s_es or s_en:
            overlaps.append(len(s_es & s_en) / max(len(s_es | s_en), 1))
    if overlaps:
        avg = sum(overlaps) / len(overlaps)
        logger.info("cross-lingual jaccard overlap (top-%d): %.3f", top_k, avg)
        reports.append(
            {
                "meta": "cross_lingual_overlap",
                "avg_jaccard": avg,
                "n_pairs": len(overlaps),
            }
        )
    return reports


# ----------------------------------------------------------------------------
# Reporte / summary.
# ----------------------------------------------------------------------------


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Escribe filas como CSV usando pandas (mejor manejo de nulls/orden)."""
    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)


def print_summary(
    rows: list[dict[str, Any]],
    best: dict[str, Any],
    gen_scores: dict[str, float],
    manual_reports: list[dict[str, Any]],
) -> str:
    import pandas as pd

    df = pd.DataFrame(rows)
    df_sorted = df.sort_values(
        by=["hit_rate", "mrr"], ascending=[False, False]
    ).reset_index(drop=True)

    lines: list[str] = []
    lines.append("=" * 78)
    lines.append("RAG EVAL SUMMARY")
    lines.append("=" * 78)
    lines.append("")
    lines.append("Top 5 configs (ordenadas por hit_rate, mrr):")
    lines.append(df_sorted.head(5).to_string(index=False))
    lines.append("")
    lines.append(
        f"Config ganadora: chunk_size={best['chunk_size']}, "
        f"chunk_overlap={best['chunk_overlap']}, top_k={best['top_k']}"
    )
    precision_key = f"precision@{best['top_k']}"
    lines.append(
        f"  hit_rate={best['hit_rate']:.4f}  mrr={best['mrr']:.4f}  "
        f"{precision_key}={best.get(precision_key, 0):.4f}"
    )
    if gen_scores:
        lines.append(
            f"  faithfulness={gen_scores.get('faithfulness_score', 0):.4f}  "
            f"relevancy={gen_scores.get('relevancy_score', 0):.4f}  "
            f"(evaluadas n={gen_scores.get('n_queries_evaluated', 0)})"
        )
    lines.append("")
    lines.append("Razón: mayor hit_rate y (empate) mayor mrr; la config gana el "
                 "balance retrieval-vs-generation cuando faithfulness/relevancy también "
                 "son altos.")
    lines.append("")

    # Trampa: éxito si respondió no-info.
    trampa = [r for r in manual_reports if r.get("tipo_de_pregunta") == "trampa"]
    if trampa:
        acertadas = sum(1 for r in trampa if r.get("is_no_info"))
        lines.append(
            f"Preguntas trampa: {acertadas}/{len(trampa)} respondieron 'no tengo información' "
            "(mayor = menos alucinación)."
        )

    cross = [r for r in manual_reports if r.get("meta") == "cross_lingual_overlap"]
    if cross:
        c = cross[0]
        lines.append(
            f"Cross-lingual: Jaccard promedio top-{best['top_k']} = "
            f"{c['avg_jaccard']:.3f} sobre {c['n_pairs']} pares es/en."
        )
    lines.append("=" * 78)
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Main.
# ----------------------------------------------------------------------------


async def main() -> None:
    load_dotenv(override=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    logger.info("=== RAG eval start ===")

    # 1) Corpus + LLM + embed model (embed doc-side y query-side).
    docs = load_corpus_sample()
    llm = build_llm()
    embed_model_doc = build_embed_model(EMBEDDING_TASK_TYPE_DOC)
    embed_model_query = build_embed_model(EMBEDDING_TASK_TYPE_QUERY)

    # 2) Sweep de retrieval — por cada (chunk_size, chunk_overlap):
    #    a. re-chunkea, b. re-genera QA, c. construye índice, d. evalúa cada top_k.
    all_rows: list[dict[str, Any]] = []
    all_synthetic_by_combo: dict[tuple[int, int], list[SyntheticQA]] = {}
    all_indices_by_combo: dict[tuple[int, int], VectorStoreIndex] = {}

    for chunk_size in SWEEP_CHUNK_SIZES:
        for chunk_overlap in SWEEP_CHUNK_OVERLAPS:
            combo = (chunk_size, chunk_overlap)
            logger.info("=== combo chunk_size=%d overlap=%d ===", *combo)

            nodes = build_nodes(docs, chunk_size, chunk_overlap)
            # Preservamos el mismo embed model (doc-side) al indexar.
            index = build_in_memory_index(nodes, embed_model_doc)
            all_indices_by_combo[combo] = index

            synthetic = await generate_synthetic_qa(
                nodes=nodes,
                llm=llm,
                sample_size=MAX_QGEN_CHUNKS,
                questions_per_chunk=QUESTIONS_PER_CHUNK,
            )
            all_synthetic_by_combo[combo] = synthetic

            for top_k in SWEEP_TOP_KS:
                # Query-time necesita el embed model con task_type=RETRIEVAL_QUERY.
                Settings.embed_model = embed_model_query
                retriever = index.as_retriever(similarity_top_k=top_k)
                metrics = await evaluate_retrieval_for_config(
                    retriever=retriever, synthetic_qa=synthetic, top_k=top_k
                )
                row = {
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "top_k": top_k,
                    "hit_rate": metrics["hit_rate"],
                    "mrr": metrics["mrr"],
                    f"precision@{top_k}": metrics[f"precision@{top_k}"],
                    "n_queries": metrics["n_queries"],
                }
                all_rows.append(row)
                logger.info("row: %s", row)
                # Restaurar embed doc para próximo indexado si hay.
                Settings.embed_model = embed_model_doc

    # 3) Guardar dataset combinado (synthetic union manual).
    # Toma el primer combo para exportar la synthetic (documenta el chunking base).
    base_combo = (SWEEP_CHUNK_SIZES[0], SWEEP_CHUNK_OVERLAPS[0])
    combined = merged_dataset_dict(
        synthetic=all_synthetic_by_combo.get(base_combo, []),
        manual=MANUAL_QUESTIONS,
    )
    (OUT_DIR / "qa_dataset.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info("qa_dataset.json escrito (%d synthetic, %d manual usadas)",
                len(combined["synthetic"]), len(combined["manual"]))

    # 4) CSV del sweep.
    write_csv(all_rows, OUT_DIR / "retrieval_sweep.csv")

    # 5) Best config: por hit_rate descendente, desempate por mrr.
    best_row = max(all_rows, key=lambda r: (r["hit_rate"], r["mrr"]))
    best_combo = (best_row["chunk_size"], best_row["chunk_overlap"])
    best_top_k = best_row["top_k"]
    best_index = all_indices_by_combo[best_combo]
    best_synthetic = all_synthetic_by_combo[best_combo]

    # 6) Generación scores (faithfulness/relevancy) sobre el ganador.
    Settings.embed_model = embed_model_query
    gen_scores = await evaluate_generation_for_best(
        index=best_index,
        llm=llm,
        top_k=best_top_k,
        qa_sample=best_synthetic,
    )
    write_csv([{**best_row, **gen_scores}], OUT_DIR / "generation_scores.csv")

    # 7) Preguntas manuales sobre el ganador.
    manual_reports = await evaluate_manual_questions(
        index=best_index, llm=llm, top_k=best_top_k
    )
    (OUT_DIR / "manual_report.json").write_text(
        json.dumps(manual_reports, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 8) Summary.
    summary = print_summary(all_rows, best_row, gen_scores, manual_reports)
    (OUT_DIR / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    logger.info("eval finished in %.1fs", time.perf_counter() - t_start)


if __name__ == "__main__":
    asyncio.run(main())
