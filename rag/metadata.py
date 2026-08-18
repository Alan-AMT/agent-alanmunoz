"""Parseo de metadata a partir del nombre de archivo de los PDFs de /data.

Los archivos siguen convenciones heterogéneas — se prueban patrones en orden
y el primero que hace match determina `doc_type` y campos numéricos opcionales
(`año`, `trimestre`, `mes`), todos como `int` para permitir filtros
numéricos en Pinecone.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)


MESES_ES: dict[str, int] = {
    "Ene": 1,
    "Feb": 2,
    "Mzo": 3,
    "Abr": 4,
    "May": 5,
    "Jun": 6,
    "Jul": 7,
    "Ago": 8,
    "Sep": 9,
    "Oct": 10,
    "Nov": 11,
    "Dic": 12,
}


def trimestre_from_mes(mes: int) -> int:
    """Devuelve el trimestre (1-4) al que pertenece un mes (1-12)."""
    return (mes - 1) // 3 + 1


_MESES_ALT = "|".join(MESES_ES.keys())

# El orden importa: patrones más específicos primero.
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^Estado de Situaci[oó]?n Financiera (\d)T(\d{2})", re.IGNORECASE), "estado_situacion_financiera_trimestral"),
    (re.compile(r"^(\d)T(\d{2})[_.]"), "reporte_trimestral"),
    (re.compile(rf"^gfnorte_({_MESES_ALT})(\d{{2}})_balance", re.IGNORECASE), "balance_mensual"),
    (re.compile(r"^EEFF\s+(\d{4})", re.IGNORECASE), "estados_financieros_anual"),
    (re.compile(r"^CNBV.*?(\d{4})", re.IGNORECASE), "reporte_cnbv"),
    (re.compile(r"^Informe Anual.*?(\d{4})", re.IGNORECASE), "informe_anual"),
    (re.compile(r"^Reporte Anual.*?(\d{4})", re.IGNORECASE), "reporte_anual"),
]


def parse_metadata(filename: str) -> dict:
    """Extrae metadata desde `filename`.

    Devuelve siempre `doc_type`. Agrega `año`, `trimestre`, `mes` solo cuando el
    patrón que hizo match los produce (los campos ausentes no se emiten).
    """
    # Caso especial confirmado: informe anual 2025 sin año explícito en el nombre.
    if filename.startswith("IA Banorte ESP"):
        return {"doc_type": "informe_anual", "año": 2025}

    for pattern, doc_type in _PATTERNS:
        match = pattern.match(filename)
        if not match:
            continue

        if doc_type == "estado_situacion_financiera_trimestral":
            trimestre = int(match.group(1))
            año = 2000 + int(match.group(2))
            return {"doc_type": doc_type, "año": año, "trimestre": trimestre}

        if doc_type == "reporte_trimestral":
            trimestre = int(match.group(1))
            año = 2000 + int(match.group(2))
            return {"doc_type": doc_type, "año": año, "trimestre": trimestre}

        if doc_type == "balance_mensual":
            mes_str = match.group(1).capitalize()
            mes = MESES_ES[mes_str]
            año = 2000 + int(match.group(2))
            return {
                "doc_type": doc_type,
                "año": año,
                "trimestre": trimestre_from_mes(mes),
                "mes": mes,
            }

        # Anuales: solo año.
        año = int(match.group(1))
        return {"doc_type": doc_type, "año": año}

    logger.warning("parse_metadata: no pattern matched for filename=%r", filename)
    return {"doc_type": "desconocido"}
