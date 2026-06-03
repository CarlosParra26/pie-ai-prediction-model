"""
Reglas de asignación de nivel según resultados por competencia (placement test).

Competencias:
  co — comprensión oral
  ce — comprensión escrita
  po — producción oral
  pe — producción escrita

Reglas (orden de aplicación):
  1. Moda: mismo nivel en 2+ competencias → nivel más frecuente.
  2. Tres iguales: mismo nivel en 3 de 4 → ese nivel.
  3. Comprensiones básicas (A1/A2) y producciones superiores (B1+) → priorizar comprensión (máximo de co/ce).
  4. Las cuatro distintas → mínimo entre po y pe.
"""

from __future__ import annotations

from collections import Counter
from typing import Final

COMPETENCY_KEYS: Final[tuple[str, ...]] = ("co", "ce", "po", "pe")
COMPRENSIONES: Final[tuple[str, ...]] = ("co", "ce")
PRODUCCIONES: Final[tuple[str, ...]] = ("po", "pe")

# Orden CEFR (incluye C1/C2 para exámenes con niveles altos)
CEFR_ORDER: Final[list[str]] = ["A1", "A2", "B1", "B2", "C1", "C2"]
CEFR_INDEX: Final[dict[str, int]] = {n: i for i, n in enumerate(CEFR_ORDER)}

BAJOS: Final[frozenset[str]] = frozenset({"A1", "A2"})
ALTOS: Final[frozenset[str]] = frozenset({"B1", "B2", "C1", "C2"})

# Niveles DELF finos del modelo → banda CEFR para las reglas
DELF_TO_CEFR: Final[dict[str, str]] = {
    "A1-": "A1",
    "A1": "A1",
    "A1+": "A1",
    "A2-": "A2",
    "A2": "A2",
    "A2+": "A2",
    "B1-": "B1",
    "B1": "B1",
    "B1+": "B1",
    "B2-": "B2",
    "B2": "B2",
    "B2+": "B2",
}


def normalize_to_cefr(level: str) -> str:
    """Convierte etiqueta DELF/CEFR a banda CEFR usada por las reglas."""
    cleaned = (level or "").strip().upper()
    if cleaned in CEFR_INDEX:
        return cleaned
    if cleaned in DELF_TO_CEFR:
        return DELF_TO_CEFR[cleaned]
    base = cleaned.rstrip("+-")
    if base in CEFR_INDEX:
        return base
    raise ValueError(f"Nivel no reconocido: {level!r}")


def cefr_index(level: str) -> int:
    return CEFR_INDEX[normalize_to_cefr(level)]


def menor_nivel(*niveles: str) -> str:
    return min(niveles, key=cefr_index)


def mayor_nivel(*niveles: str) -> str:
    return max(niveles, key=cefr_index)


def validate_competencies(competencies: dict[str, str]) -> dict[str, str]:
    """Valida y normaliza las cuatro competencias a bandas CEFR."""
    missing = set(COMPETENCY_KEYS) - set(competencies)
    if missing:
        raise ValueError(f"Faltan competencias: {sorted(missing)}")

    normalized: dict[str, str] = {}
    invalid: dict[str, str] = {}
    for key in COMPETENCY_KEYS:
        raw = competencies[key]
        try:
            normalized[key] = normalize_to_cefr(raw)
        except ValueError:
            invalid[key] = raw

    if invalid:
        raise ValueError(f"Niveles inválidos: {invalid}")

    return normalized


def _moda(niveles: list[str]) -> tuple[list[str], int]:
    counter = Counter(niveles)
    max_count = max(counter.values())
    winners = [nivel for nivel, count in counter.items() if count == max_count]
    return winners, max_count


def regla_comprension_prioritaria(comp: dict[str, str]) -> tuple[str, str] | None:
    """
    Regla 3: comprensiones en A1/A2 y producciones en B1+ → nivel más alto de comprensión.
    """
    comp_bajas = all(comp[k] in BAJOS for k in COMPRENSIONES)
    prod_altas = all(comp[k] in ALTOS for k in PRODUCCIONES)
    if comp_bajas and prod_altas:
        nivel = mayor_nivel(comp["co"], comp["ce"])
        return nivel, "regla_3_comprension_prioritaria"
    return None


def regla_tres_iguales(comp: dict[str, str]) -> tuple[str, str] | None:
    """Regla 2: tres competencias con el mismo nivel."""
    vals = [comp[k] for k in COMPETENCY_KEYS]
    winners, max_count = _moda(vals)
    if max_count >= 3 and len(winners) == 1:
        return winners[0], "regla_2_tres_iguales"
    return None


def regla_moda(comp: dict[str, str]) -> tuple[str, str] | None:
    """Regla 1: dos o más competencias comparten el nivel más frecuente."""
    vals = [comp[k] for k in COMPETENCY_KEYS]
    winners, max_count = _moda(vals)
    if max_count < 2:
        return None
    if len(winners) == 1:
        return winners[0], "regla_1_moda"
    return (
        menor_nivel(comp["po"], comp["pe"]),
        "regla_1_empate_moda_menor_produccion",
    )


def regla_todas_diferentes(comp: dict[str, str]) -> tuple[str, str] | None:
    """Regla 4: cuatro niveles distintos → mínimo entre producción oral y escrita."""
    vals = [comp[k] for k in COMPETENCY_KEYS]
    if len(set(vals)) == 4:
        return (
            menor_nivel(comp["po"], comp["pe"]),
            "regla_4_todas_diferentes",
        )
    return None


RULES = (
    regla_comprension_prioritaria,
    regla_tres_iguales,
    regla_moda,
    regla_todas_diferentes,
)


def decide_level(competencies: dict[str, str]) -> tuple[str, str]:
    """
    Aplica las reglas de asignación.

    Returns:
        (nivel_cefr, nombre_regla)
    """
    comp = validate_competencies(competencies)

    for rule in RULES:
        result = rule(comp)
        if result is not None:
            return result

    vals = [comp[k] for k in COMPETENCY_KEYS]
    winners, _ = _moda(vals)
    return winners[0], "fallback_moda"


def cefr_to_delf_label(cefr_level: str) -> str:
    """Mapea banda CEFR a etiqueta DELF representativa del API."""
    mapping = {
        "A1": "A1",
        "A2": "A2",
        "B1": "B1",
        "B2": "B2",
        "C1": "B2+",
        "C2": "B2+",
    }
    return mapping.get(normalize_to_cefr(cefr_level), "A2")
