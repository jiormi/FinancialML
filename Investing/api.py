"""API REST sobre Inversion.py: screening cuantitativo + proyección Monte Carlo.

Arranque (desde la carpeta Investing/):
    python api.py                        -> http://127.0.0.1:8001
    PORT=9000 python api.py              -> otro puerto
    uvicorn api:app --reload --port 8001 (equivalente)

Interfaz web en http://127.0.0.1:8001 y documentación en /docs

Ejemplos:
    curl "http://127.0.0.1:8001/analisis?tickers=DELL,TER,SMTC"
    curl "http://127.0.0.1:8001/analisis/ASML.AS?horizontes=126,252"
    curl -X POST http://127.0.0.1:8001/analisis \
         -H "Content-Type: application/json" \
         -d '{"tickers": ["DELL", "TER"], "horizontes": [126], "n_simulaciones": 5000}'
"""

import math
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import Inversion
import graficos

# Inversion.py informa por consola con print(). En la API eso solo ensucia el log
# del servidor (y con hilos se mezcla), así que lo silenciamos para este módulo.
# Ejecutar `python Inversion.py` directamente sigue imprimiendo como siempre.
Inversion.print = lambda *args, **kwargs: None

MAX_TICKERS = 25
MAX_SIMULACIONES = 50_000
CACHE_TTL_SEG = 15 * 60  # yfinance no cambia tanto en 15 min y evita rate-limits
MAX_WORKERS = 4

app = FastAPI(
    title="Inversion API",
    description="Screening cuantitativo (17 criterios) y proyección de precio "
    "Monte Carlo (GBM+CAPM+Momentum o Merton Jump-Diffusion) para un grupo de empresas.",
    version="1.0.0",
)

_cache: dict = {}
_cache_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=MAX_WORKERS)
# Limita las descargas simultáneas a Yahoo aunque lleguen muchas peticiones a la vez
_limite_yahoo = threading.BoundedSemaphore(MAX_WORKERS)
FRONTEND = pathlib.Path(__file__).parent / "static" / "index.html"


class PeticionAnalisis(BaseModel):
    tickers: list[str] = Field(..., min_length=1, max_length=MAX_TICKERS,
                               examples=[["DELL", "TER", "SMTC"]])
    horizontes: list[int] = Field(default=[126, 252],
                                  description="Días hábiles a proyectar (126 ≈ 6 meses, 252 ≈ 1 año). "
                                  "Lista vacía = sin proyección.")
    n_simulaciones: int = Field(default=10_000, ge=100, le=MAX_SIMULACIONES)


def _a_json(obj):
    """Convierte tipos numpy/pandas y NaN/inf a algo serializable en JSON."""
    if isinstance(obj, dict):
        return {str(k): _a_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_a_json(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    return obj


def _analizar_ticker(ticker: str, horizontes: tuple, n_sim: int) -> dict:
    clave = (ticker, horizontes, n_sim)
    with _cache_lock:
        hit = _cache.get(clave)
        if hit and time.time() - hit[0] < CACHE_TTL_SEG:
            return hit[1]

    try:
        with _limite_yahoo:
            resultado = _calcular(ticker, horizontes, n_sim)
    except Exception as e:  # un ticker roto no debe tumbar todo el lote
        resultado = {"ticker": ticker, "error": f"{type(e).__name__}: {e}"}

    resultado = _a_json(resultado)
    if "error" not in resultado:  # no cacheamos errores (pueden ser transitorios)
        with _cache_lock:
            _cache[clave] = (time.time(), resultado)
    return resultado


def _bandas(trayectorias: np.ndarray, precio_actual: float, puntos: int = 60) -> dict:
    """Percentiles de las trayectorias a lo largo del tiempo (para el gráfico de abanico)."""
    dias = trayectorias.shape[0]
    paso = max(1, dias // puntos)
    idx = np.unique(np.r_[np.arange(paso - 1, dias, paso), dias - 1])
    pct = np.percentile(trayectorias[idx], [5, 25, 50, 75, 95], axis=1)
    bandas = {"dia": [0] + (idx + 1).tolist()}
    for nombre, fila in zip(["p5", "p25", "p50", "p75", "p95"], pct):
        bandas[nombre] = [precio_actual] + fila.tolist()
    return bandas


def _calcular(ticker: str, horizontes: tuple, n_sim: int) -> dict:
    resultado = Inversion.evaluar_estrategia(ticker)
    if resultado is None:
        return {"ticker": ticker, "error": "Sin resultado"}
    if "error" in resultado:
        return resultado
    proyecciones = []
    for dias in horizontes:
        _, trayectorias, resumen = Inversion.simular_proyeccion_adaptativa(
            ticker, n_simulaciones=n_sim, dias_proyeccion=dias
        )
        if resumen is not None:
            resumen["bandas"] = _bandas(trayectorias, resumen["precio_actual"])
            proyecciones.append(resumen)
    resultado["proyecciones"] = proyecciones
    return resultado


def _analizar_lote(tickers: list[str], horizontes: list[int], n_sim: int) -> dict:
    tickers = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
    if not tickers:
        raise HTTPException(400, "Debes indicar al menos un ticker.")
    if len(tickers) > MAX_TICKERS:
        raise HTTPException(400, f"Máximo {MAX_TICKERS} tickers por petición.")
    if any(d < 1 or d > 2520 for d in horizontes):
        raise HTTPException(400, "Cada horizonte debe estar entre 1 y 2520 días.")

    hz = tuple(horizontes)
    resultados = list(_pool.map(lambda t: _analizar_ticker(t, hz, n_sim), tickers))

    validos = [r for r in resultados if "error" not in r]
    ranking = sorted(validos, key=lambda r: r["porcentaje"], reverse=True)
    return {
        "resultados": resultados,
        "ranking": [
            {"ticker": r["ticker"], "nombre": r.get("nombre"),
             "porcentaje": r["porcentaje"], "veredicto": r["veredicto"]}
            for r in ranking
        ],
        "errores": [r for r in resultados if "error" in r],
    }


def _parse_lista(texto: str, tipo=str) -> list:
    try:
        return [tipo(x.strip()) for x in texto.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(400, f"Lista no válida: {texto!r}")


@app.get("/", include_in_schema=False)
def raiz():
    return FileResponse(FRONTEND)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/analisis", summary="Analiza un grupo de empresas (query string)")
def analisis_get(
    tickers: str = Query(..., description="Tickers separados por coma", examples=["DELL,TER,SMTC"]),
    horizontes: str = Query("126,252", description="Días a proyectar separados por coma; vacío = sin proyección"),
    n_simulaciones: int = Query(10_000, ge=100, le=MAX_SIMULACIONES),
):
    return _analizar_lote(_parse_lista(tickers), _parse_lista(horizontes, int), n_simulaciones)


@app.post("/analisis", summary="Analiza un grupo de empresas (JSON)")
def analisis_post(peticion: PeticionAnalisis):
    return _analizar_lote(peticion.tickers, peticion.horizontes, peticion.n_simulaciones)


@app.get("/analisis/{ticker}", summary="Analiza una sola empresa")
def analisis_ticker(
    ticker: str,
    horizontes: str = Query("126,252"),
    n_simulaciones: int = Query(10_000, ge=100, le=MAX_SIMULACIONES),
):
    r = _analizar_ticker(ticker.strip().upper(), tuple(_parse_lista(horizontes, int)), n_simulaciones)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


@app.get("/graficos/{ticker}", summary="Series históricas de cada criterio (para gráficos)")
def graficos_ticker(ticker: str):
    ticker = ticker.strip().upper()
    clave = ("graficos", ticker)
    with _cache_lock:
        hit = _cache.get(clave)
        if hit and time.time() - hit[0] < CACHE_TTL_SEG:
            return hit[1]
    try:
        with _limite_yahoo:
            r = _a_json(graficos.series_criterios(ticker))
    except Exception as e:
        raise HTTPException(502, f"{type(e).__name__}: {e}")
    if "error" in r:
        raise HTTPException(404, r["error"])
    with _cache_lock:
        _cache[clave] = (time.time(), r)
    return r


@app.delete("/cache", summary="Vacía la caché de resultados")
def vaciar_cache():
    with _cache_lock:
        n = len(_cache)
        _cache.clear()
    return {"eliminadas": n}


if __name__ == "__main__":
    # python api.py              -> http://127.0.0.1:8001
    # PORT=9000 python api.py    -> otro puerto
    import os
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=int(os.environ.get("PORT", 8001)), reload=True)
