"""Detección de librerías opcionales.

Cada módulo de análisis usa la librería "oficial" (arch, tick, PySR, MAPIE) si
está instalada y, si no, cae a una implementación propia más sencilla. Así el
pipeline corre en cualquier entorno, pero los resultados de producción deben
obtenerse con las librerías reales (ver ``quantlab doctor``).
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Backend:
    name: str          # nombre del paquete pip
    module: str        # módulo a importar
    role: str          # para qué se usa en el pipeline

    @property
    def available(self) -> bool:
        try:
            importlib.import_module(self.module)
            return True
        except Exception:  # ImportError, errores de Julia, etc.
            return False

    @property
    def version(self) -> str | None:
        try:
            mod = importlib.import_module(self.module)
            return getattr(mod, "__version__", "unknown")
        except Exception:
            return None


ARCH = Backend("arch", "arch", "GARCH, tests de raíz unitaria, bootstrap y test SPA")
TICK = Backend("tick", "tick.hawkes", "Procesos de Hawkes sobre eventos extremos")
PYSR = Backend("pysr", "pysr", "Regresión simbólica (requiere Julia)")
MAPIE = Backend("mapie", "mapie.regression", "Intervalos conformales de predicción")

ALL = (ARCH, TICK, PYSR, MAPIE)


def report() -> list[dict]:
    """Estado de cada backend; útil para logs y para el informe final."""
    out = []
    for b in ALL:
        ok = b.available
        out.append({
            "package": b.name,
            "role": b.role,
            "available": ok,
            "version": b.version if ok else None,
        })
    return out
