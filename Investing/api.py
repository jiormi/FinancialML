"""REST API on top of screener.py: quantitative screening + Monte Carlo projection.

Run (from the Investing/ folder):
    python api.py                        -> http://127.0.0.1:8001
    PORT=9000 python api.py              -> another port
    uvicorn api:app --reload --port 8001 (equivalent)

Web UI at http://127.0.0.1:8001 and interactive docs at /docs

Examples:
    curl "http://127.0.0.1:8001/analysis?tickers=DELL,TER,SMTC"
    curl "http://127.0.0.1:8001/analysis/ASML.AS?horizons=126,252"
    curl -X POST http://127.0.0.1:8001/analysis \
         -H "Content-Type: application/json" \
         -d '{"tickers": ["DELL", "TER"], "horizons": [126], "n_simulations": 5000}'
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

import charts
import screener

# screener.py reports to the console with print(). In the API that only clutters
# the server log (and interleaves across threads), so it is silenced for that module.
# Running `python screener.py` directly still prints as usual.
screener.print = lambda *args, **kwargs: None

MAX_TICKERS = 25
MAX_SIMULATIONS = 50_000
CACHE_TTL_SEC = 15 * 60  # yfinance data barely changes in 15 min, and it avoids rate limits
MAX_WORKERS = 4

app = FastAPI(
    title="Stock Screener API",
    description="Quantitative screening (19 criteria) and Monte Carlo price projection "
    "(GBM + CAPM + momentum or Merton jump-diffusion) for a group of companies.",
    version="1.0.0",
)

_cache: dict = {}
_cache_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=MAX_WORKERS)
# Caps concurrent Yahoo downloads even when many requests arrive at once
_yahoo_limit = threading.BoundedSemaphore(MAX_WORKERS)
FRONTEND = pathlib.Path(__file__).parent / "static" / "index.html"


class AnalysisRequest(BaseModel):
    tickers: list[str] = Field(..., min_length=1, max_length=MAX_TICKERS,
                               examples=[["DELL", "TER", "SMTC"]])
    horizons: list[int] = Field(default=[126, 252],
                                description="Trading days to project (126 ≈ 6 months, 252 ≈ 1 year). "
                                "Empty list = no projection.")
    n_simulations: int = Field(default=10_000, ge=100, le=MAX_SIMULATIONS)


def _to_json(obj):
    """Convert numpy/pandas types and NaN/inf into something JSON-serialisable."""
    if isinstance(obj, dict):
        return {str(k): _to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    return obj


def _cached(key, compute):
    """Return a cached result if still fresh; otherwise compute it (errors are not cached)."""
    with _cache_lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < CACHE_TTL_SEC:
            return hit[1]
    result = compute()
    if "error" not in result:  # errors may be transient
        with _cache_lock:
            _cache[key] = (time.time(), result)
    return result


def _analyse_ticker(ticker: str, horizons: tuple, n_sim: int) -> dict:
    def compute():
        try:
            with _yahoo_limit:
                return _to_json(_compute(ticker, horizons, n_sim))
        except Exception as e:  # one broken ticker must not take down the whole batch
            return {"ticker": ticker, "error": f"{type(e).__name__}: {e}"}

    return _cached((ticker, horizons, n_sim), compute)


def _bands(paths: np.ndarray, current_price: float, points: int = 60) -> dict:
    """Percentiles of the simulated paths over time (for the fan chart)."""
    days = paths.shape[0]
    step = max(1, days // points)
    idx = np.unique(np.r_[np.arange(step - 1, days, step), days - 1])
    pct = np.percentile(paths[idx], [5, 25, 50, 75, 95], axis=1)
    bands = {"day": [0] + (idx + 1).tolist()}
    for name, row in zip(["p5", "p25", "p50", "p75", "p95"], pct):
        bands[name] = [current_price] + row.tolist()
    return bands


def _compute(ticker: str, horizons: tuple, n_sim: int) -> dict:
    result = screener.evaluate_strategy(ticker)
    if result is None:
        return {"ticker": ticker, "error": "No result"}
    if "error" in result:
        return result
    projections = []
    for days in horizons:
        _, paths, summary = screener.simulate_adaptive_projection(
            ticker, n_simulations=n_sim, projection_days=days
        )
        if summary is not None:
            summary["bands"] = _bands(paths, summary["current_price"])
            projections.append(summary)
    result["projections"] = projections
    return result


def _analyse_batch(tickers: list[str], horizons: list[int], n_sim: int) -> dict:
    tickers = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
    if not tickers:
        raise HTTPException(400, "Provide at least one ticker.")
    if len(tickers) > MAX_TICKERS:
        raise HTTPException(400, f"At most {MAX_TICKERS} tickers per request.")
    if any(d < 1 or d > 2520 for d in horizons):
        raise HTTPException(400, "Each horizon must be between 1 and 2520 days.")

    hz = tuple(horizons)
    results = list(_pool.map(lambda t: _analyse_ticker(t, hz, n_sim), tickers))

    valid = [r for r in results if "error" not in r]
    ranking = sorted(valid, key=lambda r: r["percentage"], reverse=True)
    return {
        "results": results,
        "ranking": [
            {"ticker": r["ticker"], "name": r.get("name"),
             "percentage": r["percentage"], "verdict": r["verdict"]}
            for r in ranking
        ],
        "errors": [r for r in results if "error" in r],
    }


def _parse_list(text: str, kind=str) -> list:
    try:
        return [kind(x.strip()) for x in text.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(400, f"Invalid list: {text!r}")


@app.get("/", include_in_schema=False)
def root():
    return FileResponse(FRONTEND)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/analysis", summary="Analyse a group of companies (query string)")
def analysis_get(
    tickers: str = Query(..., description="Comma-separated tickers", examples=["DELL,TER,SMTC"]),
    horizons: str = Query("126,252", description="Comma-separated days to project; empty = no projection"),
    n_simulations: int = Query(10_000, ge=100, le=MAX_SIMULATIONS),
):
    return _analyse_batch(_parse_list(tickers), _parse_list(horizons, int), n_simulations)


@app.post("/analysis", summary="Analyse a group of companies (JSON)")
def analysis_post(request: AnalysisRequest):
    return _analyse_batch(request.tickers, request.horizons, request.n_simulations)


@app.get("/analysis/{ticker}", summary="Analyse a single company")
def analysis_ticker(
    ticker: str,
    horizons: str = Query("126,252"),
    n_simulations: int = Query(10_000, ge=100, le=MAX_SIMULATIONS),
):
    r = _analyse_ticker(ticker.strip().upper(), tuple(_parse_list(horizons, int)), n_simulations)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


@app.get("/charts/{ticker}", summary="Historical series of each criterion (for charts)")
def charts_ticker(ticker: str):
    ticker = ticker.strip().upper()

    def compute():
        try:
            with _yahoo_limit:
                return _to_json(charts.criteria_series(ticker))
        except Exception as e:
            raise HTTPException(502, f"{type(e).__name__}: {e}")

    r = _cached(("charts", ticker), compute)
    if "error" in r:
        raise HTTPException(404, r["error"])
    return r


@app.delete("/cache", summary="Clear the results cache")
def clear_cache():
    with _cache_lock:
        n = len(_cache)
        _cache.clear()
    return {"removed": n}


if __name__ == "__main__":
    # python api.py              -> http://127.0.0.1:8001
    # PORT=9000 python api.py    -> another port
    import os
    import uvicorn

    uvicorn.run("api:app", host="127.0.0.1", port=int(os.environ.get("PORT", 8001)), reload=True)
