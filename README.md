# chat-harness — RAG conversacional sobre reportes de Grupo Financiero Banorte

Asistente conversacional que responde preguntas sobre el corpus documental de
GFNorte (informes anuales, reportes trimestrales, estados de situación
financiera, balances mensuales, reportes CNBV) con recuperación semántica en
Pinecone y guardrails de entrada/salida antes/después del LLM.

- **LLM chat**: `gemini-3.5-flash` vía `google-genai`.
- **Embeddings**: `gemini-embedding-001` (dim 768, `task_type=RETRIEVAL_DOCUMENT`
  en ingesta y `RETRIEVAL_QUERY` en consulta).
- **Vector store**: Pinecone serverless (aws / us-east-1), índice `reto-banorte`.
- **Orquestación**: LlamaIndex para chunking + retrieval; loop de tool calling
  manual (auto function calling desactivado) sobre el SDK de google-genai.
- **API**: FastAPI + UI mínima con Jinja2/Tailwind.

---

## 1. Requisitos

### Variables de entorno (`.env` en la raíz)

```env
# Key para el LLM de chat + guardrails (Gemini generativo, gemini-3.5-flash).
GEMINI_API_KEY=<tu key>

# Key para embeddings (gemini-embedding-001). DEBE PERMITIR EL MODELO
# gemini-embedding-001. Si tu GEMINI_API_KEY va a través de un AI Gateway
# que restringe modelos de embeddings, usa una key separada aquí.
EMBEDDINGS_KEY=<tu key con permiso a gemini-embedding-001>

# Key de Pinecone.
PINECONE_KEY=<tu key de Pinecone>
```

> **Importante sobre `EMBEDDINGS_KEY`**: si tu `GEMINI_API_KEY` está
> emitida por un AI Gateway (por ejemplo, una key con prefijo `aigw_`) puede
> tener restringidos los modelos de embeddings. Este proyecto asume que
> `EMBEDDINGS_KEY` es una key que sí permite `gemini-embedding-001`.
> Genera una en <https://aistudio.google.com/apikey> si es necesario. La
> ingesta y el retriever pop-ean temporalmente `GOOGLE_GEMINI_BASE_URL`,
> `GOOGLE_GENAI_USE_VERTEXAI` y `GEMINI_CLI_CUSTOM_HEADERS` mientras
> construyen el cliente de embeddings, para hablar directo con
> `generativelanguage.googleapis.com`.

### Dependencias

```bash
uv pip install -r requirements.txt
```

Runtime (`requirements.txt`):
`fastapi`, `uvicorn[standard]`, `pydantic`, `python-dotenv`, `jinja2`,
`google-genai`, `llama-index-core`, `llama-index-embeddings-google-genai`,
`llama-index-vector-stores-pinecone`, `llama-index-llms-google-genai`,
`pinecone`, `pypdf`, `pandas`.

---

## 2. Cómo correr el proyecto

### 2.1 Ingestar los PDFs a Pinecone (una vez)

Coloca los PDFs en `data/`. Corre:

```bash
python -m rag.ingest
```

Crea el índice `reto-banorte` si no existe, extrae texto por página con
`pypdf`, parsea metadata desde el nombre de archivo (año, trimestre, mes,
`doc_type`), chunkea con `SentenceSplitter` (1024 tokens, overlap 200) y
sube los vectores.

### 2.2 Levantar la API

```bash
uvicorn main:app --reload
```

- UI de chat: <http://localhost:8000/>
- Endpoint JSON: `POST /chat` con `{"message": "...", "session_id": "..."}`

### 2.3 (Opcional) Correr el eval offline del RAG

Rellena `eval/manual_questions.py` con 5–8 preguntas manuales y corre:

```bash
python -m eval.run_evaluation
```

Detalles en la sección [Evaluación](#5-evaluación-eval).

---

## 3. Layout del repositorio

```
.
├── main.py                    # Entrypoint FastAPI
├── requirements.txt
├── .env                       # GEMINI_API_KEY, EMBEDDINGS_KEY, PINECONE_KEY
│
├── data/                      # PDFs fuente (24 archivos de GFNorte)
├── templates/chat.html        # UI del chat
│
├── api/
│   ├── routes.py              # POST /chat + GET /
│   └── schemas.py             # ChatRequest, ChatResponse, TelemetrySchema
│
├── harness/                   # Orquestación por-turno
│   ├── usecase.py             # SendChatMessageUseCase (input→LLM→output)
│   ├── gemini_agent.py        # GeminiAgent con loop de tool calling
│   ├── input_guardrail.py     # GeminiInputGuardrail (clasificador de prompts)
│   ├── output_guardrail.py    # GeminiOutputGuardrail (grounding + relevancia)
│   ├── session.py             # ChatRepositoryPort + InMemoryChatRepository
│   └── models.py              # ChatMessage, ChatSession, AgentResponse, roles
│
├── rag/                       # Capa RAG
│   ├── config.py              # Constantes (INDEX_NAME, CHUNK_SIZE, ...)
│   ├── metadata.py            # parse_metadata(filename) → dict
│   ├── ingest.py              # Pipeline PDF → chunks → embeddings → Pinecone
│   └── retriever.py           # PineconeRetrieverTool (function tool para Gemini)
│
└── eval/                      # Evaluación offline
    ├── manual_questions.py    # Placeholder de preguntas curadas
    └── run_evaluation.py      # Sweep chunk_size × overlap × top_k + faithfulness
```

---

## 4. Arquitectura del harness

### 4.1 Flujo de un turno de chat

```
POST /chat  →  SendChatMessageUseCase.execute()
    │
    ├─ 1) Recuperar/crear sesión (InMemoryChatRepository).
    │
    ├─ 2) InputGuardrail.evaluate_prompt(msg)
    │        ├─ blocked=true  → responder BLOCK_MESSAGES[category], fin.
    │        └─ blocked=false → seguir.
    │
    ├─ 3) GeminiAgent.generate_response(prompt, session)
    │        Loop hasta max_iterations:
    │          ├─ generate_content(tools=[search_banorte_financial_data], ...)
    │          ├─ response.function_calls?
    │          │     └─ sí: ejecuta PineconeRetrieverTool.retrieve(...) por
    │          │            cada call, acumula RetrievedChunk, alimenta la
    │          │            respuesta con Part.from_function_response(...).
    │          └─ no: retorna AgentResponse(text, chunks=[...serializados])
    │
    ├─ 4) if AgentResponse.chunks:
    │        OutputGuardrail.evaluate_response(prompt, response, chunks)
    │          ├─ ungrounded / irrelevant → sustituir por OUTPUT_BLOCK_MESSAGES.
    │          └─ pasa → mantener respuesta.
    │
    ├─ 5) Guardar turno (user + assistant) en la sesión.
    └─ 6) Devolver ChatResponse(session_id, response, history, telemetry).
```

### 4.2 Piezas

#### `harness/usecase.py` — `SendChatMessageUseCase`
Orquestador único de un turno. Sin lógica de negocio dentro, sólo secuencia:
sesión → input guard → agente → output guard (condicional a `chunks`) →
persistencia → telemetría. Toma repositorio y ambos guardrails por
inyección; con defaults singleton cuando corre bajo FastAPI.

#### `harness/gemini_agent.py` — `GeminiAgent`
Cliente de Gemini con **tool calling manual**:
- Registra `types.Tool(function_declarations=[retriever_tool.function_declaration])`.
- Desactiva `automatic_function_calling` (lo maneja el loop propio).
- En cada iteración inspecciona `response.function_calls`; si hay, ejecuta
  cada una vía `PineconeRetrieverTool.retrieve(...)`, acumula
  `RetrievedChunk`s y devuelve las respuestas al modelo como
  `Part.from_function_response(name=..., response={"content": ...})`.
- Termina cuando el modelo produce texto sin más llamadas. Devuelve
  `AgentResponse(text=..., chunks=[...])` donde `chunks` viene serializado
  con la metadata del fragmento (`fuente`, `p.N`, `doc_type`, `año`,
  `trimestre`, `mes`) para que el output guardrail evalúe grounding.
- System prompt define reglas estrictas de **grounding + trazabilidad +
  precisión numérica + resistencia a prompt injection**.

#### `harness/input_guardrail.py` — `GeminiInputGuardrail`
Clasificador barato (`gemini-3.5-flash` con `response_schema`) que decide
si un prompt entrante debe **bloquearse antes del agente**:
- Categorías: `off-topic`, `prompt-injection`, `toxic`, `unsupported-action`.
- Heurística determinista extra: `len(prompt) > 4000` → bloqueo por
  presunta inyección.
- Cada categoría tiene un `BLOCK_MESSAGES[category]` canónico que sustituye
  la respuesta.

#### `harness/output_guardrail.py` — `GeminiOutputGuardrail`
Evaluador de la respuesta del agente contra los `chunks` recuperados.
**Sólo se ejecuta si el agente devolvió chunks** (i.e., invocó el retriever).
- Categorías: `ungrounded` (cifras/afirmaciones no respaldadas por
  los chunks) e `irrelevant` (respuesta no aborda el prompt).
- Cuando bloquea, sustituye por `OUTPUT_BLOCK_MESSAGES[category]`.

#### `harness/session.py`
- `ChatRepositoryPort`: contrato async para persistencia de sesiones.
- `InMemoryChatRepository`: adaptador con `dict` local (placeholder;
  reemplazable por Redis / DB sin tocar el usecase).

#### `harness/models.py`
Dominio: `Role` enum, `ChatMessage` con `TextPart` / `ToolCallPart` /
`ToolResultPart`, `ChatSession`, `AgentResponse(text, chunks)`.

### 4.3 API (`api/`)

- `POST /chat` — endpoint principal, delega a `SendChatMessageUseCase`.
  Request: `{ message, session_id? }`. Response: `ChatResponse` con
  `history` (turnos user/assistant) y `telemetry` (tokens, latencia,
  `guardrail_blocked`).
- `GET /` — UI HTML (Jinja2) para probar el chat.

---

## 5. Capa RAG (`rag/`)

### 5.1 `rag/config.py`
Constantes reutilizables (misma fuente de verdad para ingesta y retriever):

| Constante | Valor | Notas |
|-----------|-------|-------|
| `INDEX_NAME` | `reto-banorte` | índice serverless en Pinecone |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | |
| `EMBEDDING_DIM` | `768` | vector custom de 768 dims |
| `EMBEDDING_TASK_TYPE_DOC` | `RETRIEVAL_DOCUMENT` | ingesta |
| `EMBEDDING_TASK_TYPE_QUERY` | `RETRIEVAL_QUERY` | consulta |
| `CHUNK_SIZE` | `1024` | tokens (SentenceSplitter) |
| `CHUNK_OVERLAP` | `200` | ~20% de solapamiento |
| `PINECONE_CLOUD` / `_REGION` / `_METRIC` | `aws` / `us-east-1` / `cosine` | |

### 5.2 `rag/metadata.py` — `parse_metadata(filename)`
Extrae metadata desde el nombre del PDF con patrones regex probados en
orden. Todos los campos numéricos como `int`, listos para filtros
numéricos en Pinecone (`año >= 2025`, etc.).

| Convención del filename | `doc_type` | Campos extra |
|-------------------------|-----------|-------------|
| `1T24_A.pdf`, `2T25_vc_.pdf` | `reporte_trimestral` | `año`, `trimestre` |
| `Estado de Situacin Financiera 2T25.pdf` | `estado_situacion_financiera_trimestral` | `año`, `trimestre` |
| `gfnorte_Mzo25_balance.pdf` | `balance_mensual` | `año`, `trimestre` (derivado), `mes` |
| `EEFF 2025 Grupo_.pdf` | `estados_financieros_anual` | `año` |
| `CNBV N 2024 GFNORTE 2_vc.pdf` | `reporte_cnbv` | `año` |
| `Informe Anual Integrado 2024_-_-_.pdf` | `informe_anual` | `año` |
| `Reporte Anual - Anexo N 2025 Grupo_vc.pdf` | `reporte_anual` | `año` |
| `IA Banorte ESP_16.pdf` (caso especial) | `informe_anual` | `año=2025` (hardcode) |
| fallback | `desconocido` | (log warning) |

### 5.3 `rag/ingest.py` — pipeline standalone
`python -m rag.ingest` corre end-to-end:
1. `load_dotenv(override=True)` para que `.env` gane sobre la shell.
2. Pop temporal de `GOOGLE_GEMINI_BASE_URL` / `GOOGLE_GENAI_USE_VERTEXAI` /
   `GEMINI_CLI_CUSTOM_HEADERS` (para que el cliente `google-genai` de
   embeddings hable directo con Google y no con un AI Gateway).
3. `Pinecone(api_key=PINECONE_KEY)`; crea `reto-banorte` si falta,
   opcionalmente hace `delete_all` para reindexar limpio.
4. `GoogleGenAIEmbedding(model=gemini-embedding-001, dim=768,
   task_type=RETRIEVAL_DOCUMENT, embed_batch_size=10, retries=6)` con
   `EMBEDDINGS_KEY`.
5. `load_pdf_documents(DATA_DIR)`: página por página con `pypdf`,
   `Document(text, metadata={**parse_metadata(...), file_name, file_path,
   page_number})`.
6. `VectorStoreIndex.from_documents(..., storage_context=PineconeVectorStore,
   show_progress=True)` — LlamaIndex chunkea con `Settings.chunk_size/overlap`
   antes de embedear.
7. Reporta `describe_index_stats()`.

### 5.4 `rag/retriever.py` — `PineconeRetrieverTool`
Tool que se le entrega al `GeminiAgent`. Expone:

- `name = "search_banorte_financial_data"`.
- `function_declaration`: `types.FunctionDeclaration` con schema JSON
  detallado por argumento; el modelo lo consume como tool nativa.
- Parámetros:
  - `query` (**requerido**) — consulta en lenguaje natural.
  - `año` (opcional, int, YYYY) — filtro por año del documento.
  - `trimestre` (opcional, int 1–4) — filtro por trimestre.
  - `mes` (opcional, int 1–12) — filtro por mes (`balance_mensual`).
  - `doc_type` (opcional, string) — uno de `reporte_trimestral`,
    `informe_anual`, `reporte_anual`, `estados_financieros_anual`,
    `estado_situacion_financiera_trimestral`, `balance_mensual`,
    `reporte_cnbv`.
- Traduce los filtros a `MetadataFilters` de LlamaIndex (`AND` de
  `MetadataFilter(key=..., operator=EQ)`).
- Devuelve `RetrieveResult(query, filters_applied, chunks, formatted)`:
  - `chunks: list[RetrievedChunk]` — texto + metadata estructurada (fuente,
    página, `doc_type`, `año`, `trimestre`, `mes`, score).
  - `formatted: str` — string listo para pasar al LLM en la
    `Part.from_function_response`.
- **Se puede invocar múltiples veces por turno** — cada llamada acumula
  chunks en el agente. Ideal para preguntas comparativas (ej. una llamada
  por trimestre, luego el modelo sintetiza).
- Init lazy del índice y del embed model, aislado de las env vars del AI
  Gateway (mismo patrón que la ingesta).
- Singleton thread-safe con `get_retriever_tool()`.

---

## 6. Evaluación (`eval/`)

Pipeline offline que **no toca el índice de producción**: reconstruye
`VectorStoreIndex` en memoria (`SimpleVectorStore`) por combinación del
sweep.

- **`eval/manual_questions.py`**: placeholder de 5–8 preguntas curadas
  (`single-doc`, `multi-hop`, `trampa`, `cross-lingual es/en`), con
  `expected_context` matcheable por metadata.
- **`eval/run_evaluation.py`** (`python -m eval.run_evaluation`):
  1. Toma un subset del corpus (`MAX_PDFS_FOR_EVAL=3`,
     `MAX_PAGES_PER_PDF=20`) reutilizando `rag.ingest.load_pdf_documents`.
  2. Sweep `chunk_size ∈ {256, 512, 1024}` × `overlap ∈ {20, 50}` × `top_k ∈ {3, 5, 10}`.
     Por combo re-chunkea, re-genera QA sintéticas con `DatasetGenerator`
     (2 preguntas/chunk sobre 15 nodos muestreados) y re-construye índice
     en memoria.
  3. Evalúa retrieval con `RetrieverEvaluator` (`HitRate`, `MRR`) +
     `Precision@k` manual.
  4. Sobre la config ganadora corre `FaithfulnessEvaluator` +
     `RelevancyEvaluator` sobre un sub-muestreo de queries.
  5. Preguntas manuales evaluadas aparte: overlap Jaccard cross-lingual
     ES↔EN, detección de "no tengo información" para trampas.
  6. Salidas en `eval/output/`: `qa_dataset.json`, `retrieval_sweep.csv`,
     `generation_scores.csv`, `manual_report.json`, `summary.txt`.
- Async con reintentos exponenciales sobre llamadas al LLM/embed.

---

## 7. Notas operativas

- **Cambiar el modelo de chat**: `harness.gemini_agent.GeminiAgent` acepta
  `model_name` en el constructor; default `gemini-3.5-flash`.
- **Cambiar el corpus**: agrega PDFs a `data/`, actualiza los patrones
  de `rag/metadata.py` si el naming no cae en las convenciones existentes,
  re-ingesta con `python -m rag.ingest`.
- **Cambiar chunk size / overlap**: edita `rag/config.py`. Ingesta y
  retriever leen las mismas constantes.
- **Otro vector store**: reemplaza `PineconeVectorStore` en
  `rag/ingest.py` y `rag/retriever.py`. La tool y el agente son agnósticos
  al backend.
- **Reemplazar `InMemoryChatRepository` por Redis**: implementa el
  `ChatRepositoryPort` y cambia `get_chat_repository()` en
  `harness/session.py`; el usecase no cambia.
