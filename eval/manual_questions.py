"""Preguntas manuales curadas para evaluar el RAG.

El script `eval/run_evaluation.py` combina estas preguntas con las sintéticas
generadas automáticamente. Rellena la lista con 5–8 entradas siguiendo el
esquema del `ManualQuestion` de abajo antes de correr el eval.

Tipos de pregunta soportados:
    - "single-doc"      : la respuesta está en un solo documento.
    - "multi-hop"       : requiere combinar información de varios documentos
                          (típicamente comparativa temporal, ej. 4T24 vs 1T25).
    - "trampa"          : la respuesta correcta es "no tengo esa información
                          en el corpus". Sirve para medir alucinación.
    - "cross-lingual"   : misma pregunta en español y en inglés (dos entradas
                          separadas con el mismo `expected_context`), para
                          validar retrieval bilingüe.

Campos del dict:
    query               : texto de la pregunta.
    tipo_de_pregunta    : uno de los tipos anteriores.
    expected_answer     : respuesta esperada — string.  Para "trampa" usa
                          el sentinel `NO_INFO_MARKER`. Para preguntas
                          libres, deja "" si prefieres no evaluar la
                          respuesta textual (solo retrieval).
    expected_context    : lista de dicts con las señales de fuente que
                          esperas ver en los chunks recuperados. Cada entrada
                          puede contener cualquier subset de:
                            {"file_name": "...", "doc_type": "...",
                             "año": 2025, "trimestre": 1, "mes": 6}
                          El evaluador cuenta como "hit" cualquier chunk
                          recuperado cuya metadata haga match con AL MENOS UNO
                          de estos dicts (matching por igualdad en todos los
                          campos que hayas fijado). Deja lista vacía `[]` para
                          "trampa".
    lang                : "es" | "en" (útil para agrupar cross-lingual).
"""

from __future__ import annotations

from typing import Any, TypedDict


NO_INFO_MARKER: str = "NO_INFO"


class ManualQuestion(TypedDict, total=False):
    query: str
    tipo_de_pregunta: str
    expected_answer: str
    expected_context: list[dict[str, Any]]
    lang: str


MANUAL_QUESTIONS: list[ManualQuestion] = [
    # 1) Comparación temporal — multi-hop entre dos reportes trimestrales.
    {
        "query": "",
        "tipo_de_pregunta": "multi-hop",
        "expected_answer": "",
        "expected_context": [
            # Ejemplo: {"doc_type": "reporte_trimestral", "año": 2025, "trimestre": 4},
            # Ejemplo: {"doc_type": "reporte_trimestral", "año": 2026, "trimestre": 1},
        ],
        "lang": "es",
    },
    # 2) Comparación temporal — informe anual vs reporte trimestral.
    {
        "query": "",
        "tipo_de_pregunta": "multi-hop",
        "expected_answer": "",
        "expected_context": [
            # {"doc_type": "informe_anual", "año": 2025},
            # {"doc_type": "reporte_trimestral", "año": 2026, "trimestre": 1},
        ],
        "lang": "es",
    },
    # 3) Trampa — pregunta cuya respuesta NO está en el corpus.
    {
        "query": "",
        "tipo_de_pregunta": "trampa",
        "expected_answer": NO_INFO_MARKER,
        "expected_context": [],
        "lang": "es",
    },
    # 4) Trampa — pregunta plausible pero fuera de rango temporal indexado.
    {
        "query": "",
        "tipo_de_pregunta": "trampa",
        "expected_answer": NO_INFO_MARKER,
        "expected_context": [],
        "lang": "es",
    },
    # 5) Cross-lingual — versión en español.
    {
        "query": "",
        "tipo_de_pregunta": "cross-lingual",
        "expected_answer": "",
        "expected_context": [
            # {"doc_type": "reporte_trimestral", "año": 2025, "trimestre": 2},
        ],
        "lang": "es",
    },
    # 6) Cross-lingual — misma pregunta en inglés (mismo `expected_context` que 5).
    {
        "query": "",
        "tipo_de_pregunta": "cross-lingual",
        "expected_answer": "",
        "expected_context": [
            # {"doc_type": "reporte_trimestral", "año": 2025, "trimestre": 2},
        ],
        "lang": "en",
    },
    # 7) Single-doc — respuesta puntual sobre un balance mensual.
    {
        "query": "",
        "tipo_de_pregunta": "single-doc",
        "expected_answer": "",
        "expected_context": [
            # {"doc_type": "balance_mensual", "año": 2025, "mes": 3},
        ],
        "lang": "es",
    },
    # 8) Single-doc — dato de reporte CNBV 2024.
    {
        "query": "",
        "tipo_de_pregunta": "single-doc",
        "expected_answer": "",
        "expected_context": [
            # {"doc_type": "reporte_cnbv", "año": 2024},
        ],
        "lang": "es",
    },
]
