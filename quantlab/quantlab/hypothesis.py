"""Contrastes e incertidumbre estadística (arch.unitroot / arch.bootstrap).

- Raíz unitaria (ADF y KPSS) sobre la serie objetivo.
- Intervalos bootstrap estacionarios (Politis-Romano) para métricas de la serie.
- Test SPA de Hansen: ¿algún modelo bate al benchmark GARCH fuera de muestra
  una vez corregido el data snooping?
"""
from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats

from . import backends

log = logging.getLogger(__name__)


def unit_root_tests(x: pd.Series) -> dict:
    x = pd.Series(x).dropna()
    if not backends.ARCH.available:
        return {"available": False, "note": "instala arch para ADF/KPSS"}
    from arch.unitroot import ADF, KPSS

    adf, kpss = ADF(x), KPSS(x)
    return {
        "available": True,
        "adf_stat": float(adf.stat), "adf_pvalue": float(adf.pvalue),
        "kpss_stat": float(kpss.stat), "kpss_pvalue": float(kpss.pvalue),
        "verdict": ("estacionaria" if adf.pvalue < 0.05 and kpss.pvalue > 0.05
                    else "ambigua" if adf.pvalue < 0.05 or kpss.pvalue > 0.05
                    else "no estacionaria"),
    }


def bootstrap_ci(x: pd.Series, func: Callable[[np.ndarray], float], reps: int = 1000,
                 level: float = 0.95, seed: int = 0) -> dict:
    """IC percentil por bootstrap estacionario con bloque óptimo."""
    arr = np.asarray(pd.Series(x).dropna(), dtype=float)
    point = float(func(arr))
    if backends.ARCH.available:
        from arch.bootstrap import StationaryBootstrap, optimal_block_length

        block = float(optimal_block_length(arr)["stationary"].iloc[0])
        bs = StationaryBootstrap(max(block, 1.0), arr, seed=seed)
        ci = bs.conf_int(lambda a: np.atleast_1d(func(a)), reps=reps, method="percentile", size=level)
        lo, hi = float(ci[0, 0]), float(ci[1, 0])
        backend = "arch"
    else:
        block = max(1.0, len(arr) ** (1 / 3))
        draws = _stationary_bootstrap(arr, block, reps, seed, func)
        lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
        backend = "fallback"
    return {"estimate": point, "ci_low": float(lo), "ci_high": float(hi),
            "level": level, "block_length": float(block), "backend": backend}


def spa_test(benchmark_loss: pd.Series, model_losses: pd.DataFrame, block_size: int,
             reps: int = 1000, seed: int = 0) -> dict:
    """H0: ningún modelo tiene menor pérdida esperada que el benchmark."""
    b = np.asarray(benchmark_loss, float)
    m = np.asarray(model_losses, float)
    out = {"mean_loss_benchmark": float(b.mean()),
           "mean_loss_models": dict(zip(model_losses.columns, m.mean(axis=0).round(6).tolist()))}
    if backends.ARCH.available:
        from arch.bootstrap import SPA

        spa = SPA(b, m, block_size=block_size, reps=reps, seed=seed)
        spa.compute()
        pv = spa.pvalues
        out.update(backend="arch.SPA", pvalue_lower=float(pv["lower"]),
                   pvalue_consistent=float(pv["consistent"]), pvalue_upper=float(pv["upper"]))
    else:
        # Fallback: Diebold-Mariano por modelo con varianza HAC y corrección de Bonferroni
        pvals = {}
        for j, name in enumerate(model_losses.columns):
            d = b - m[:, j]                      # >0 si el modelo mejora al benchmark
            pvals[name] = _dm_pvalue_one_sided(d, block_size)
        k = len(pvals)
        out.update(backend="fallback-DM-Bonferroni",
                   pvalue_consistent=float(min(1.0, min(pvals.values()) * k)),
                   dm_pvalues=pvals)
    return out


# ---------------------------------------------------------------------------
def _stationary_bootstrap(x, block, reps, seed, func):
    rng = np.random.default_rng(seed)
    n, p = len(x), 1.0 / block
    out = np.empty(reps)
    t = np.arange(n)
    for r in range(reps):
        new = rng.random(n) < p
        new[0] = True
        first = np.maximum.accumulate(np.where(new, t, 0))    # inicio del bloque actual
        starts = rng.integers(n, size=n)
        idx = (starts[first] + (t - first)) % n
        out[r] = func(x[idx])
    return out


def _dm_pvalue_one_sided(d: np.ndarray, lag: int) -> float:
    d = d - 0.0
    n, mean = len(d), d.mean()
    dc = d - mean
    lrv = dc @ dc / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        lrv += 2 * w * (dc[k:] @ dc[:-k]) / n
    t = mean / np.sqrt(max(lrv, 1e-18) / n)
    return float(1 - stats.norm.cdf(t))
