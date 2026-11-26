"""Cuantificación de incertidumbre con predicción conforme (MAPIE).

Dos esquemas:
  * split  -> SplitConformalRegressor: entrena en la primera parte del train y
              calibra con la última (cronológica, con embargo de h días).
  * aci    -> TimeSeriesRegressor(method="aci"): residuos fuera de bolsa por
              block bootstrap + Adaptive Conformal Inference, que ajusta el
              nivel online para mantener la cobertura bajo cambios de régimen.
              Las actualizaciones se retrasan h días: el objetivo de t solo se
              conoce en t+h.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

from . import backends
from .config import UncertaintyConfig

log = logging.getLogger(__name__)


def _metrics(y, lo, hi) -> dict:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    cover = (y >= lo) & (y <= hi)
    return {"coverage": float(cover.mean()), "mean_width": float(np.mean(hi - lo))}


def split_conformal(estimator, X_tr, y_tr, X_te, y_te, cfg: UncertaintyConfig,
                    horizon: int, prefit: bool = False, force_fallback: bool = False) -> tuple[pd.DataFrame, dict]:
    n = len(X_tr)
    n_cal = int(n * cfg.calib_fraction)
    X_fit, y_fit = X_tr.iloc[: n - n_cal - horizon], y_tr.iloc[: n - n_cal - horizon]
    X_cal, y_cal = X_tr.iloc[n - n_cal:], y_tr.iloc[n - n_cal:]
    use_mapie = backends.MAPIE.available and not force_fallback
    if use_mapie:
        from mapie.regression import SplitConformalRegressor

        est = estimator if prefit else clone(estimator)
        scr = SplitConformalRegressor(est, confidence_level=cfg.confidence_level, prefit=prefit)
        if not prefit:
            scr.fit(X_fit, y_fit)
        scr.conformalize(X_cal, y_cal)
        pred, pis = scr.predict_interval(X_te)
        lo, hi = pis[:, 0, 0], pis[:, 1, 0]
        backend = "mapie.SplitConformalRegressor"
    else:
        est = estimator if prefit else clone(estimator).fit(X_fit, y_fit)
        res = np.abs(np.asarray(y_cal) - est.predict(X_cal))
        k = int(np.ceil((len(res) + 1) * cfg.confidence_level))
        q = np.sort(res)[min(k, len(res)) - 1]
        pred = est.predict(X_te)
        lo, hi = pred - q, pred + q
        backend = "fallback-split"
    out = pd.DataFrame({"pred": pred, "lo": lo, "hi": hi}, index=X_te.index)
    m = _metrics(y_te, lo, hi) | {"backend": backend, "n_calibration": int(n_cal)}
    return out, m


def aci_conformal(estimator, X_tr, y_tr, X_te, y_te, cfg: UncertaintyConfig, horizon: int,
                  seed: int = 0, force_fallback: bool = False) -> tuple[pd.DataFrame, dict]:
    cl, step = cfg.confidence_level, cfg.update_every
    n_te = len(X_te)
    pred, lo, hi = np.empty(n_te), np.empty(n_te), np.empty(n_te)
    use_mapie = backends.MAPIE.available and not force_fallback
    yte = y_te.to_numpy()
    Xte = _Rows(X_te)   # slicing posicional que conserva nombres de columnas

    if use_mapie:
        from mapie.regression import TimeSeriesRegressor
        from mapie.subsample import BlockBootstrap

        cv = BlockBootstrap(n_resamplings=cfg.n_resamplings, length=max(horizon * 4, 20),
                            overlapping=True, random_state=seed)
        tsr = TimeSeriesRegressor(clone(estimator), method="aci", cv=cv, agg_function="mean")
        tsr.fit(X_tr, y_tr)          # en MAPIE 1.x fit() ya conformaliza con residuos OOB

        def predict_block(a, b):
            p, pis = tsr.predict(Xte[a:b], confidence_level=cl, ensemble=True,
                                 allow_infinite_bounds=True)
            return p, pis[:, 0, 0], pis[:, 1, 0]

        def update(a, b):
            # MAPIE itera fila a fila sobre X: necesita ndarray (avisa por nombres de columnas)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names")
                tsr.adapt_conformal_inference(Xte[a:b].to_numpy(), yte[a:b], gamma=cfg.aci_gamma,
                                              confidence_level=cl)
        backend = "mapie.TimeSeriesRegressor(aci)"
    else:
        est = clone(estimator).fit(X_tr, y_tr)
        resid = list(np.abs(y_tr.to_numpy() - est.predict(X_tr)))
        alpha_t = [1 - cl]

        def predict_block(a, b):
            p = est.predict(Xte[a:b])
            q = np.quantile(resid, min(1.0, max(0.0, 1 - alpha_t[0])))
            return p, p - q, p + q

        def update(a, b):
            p = est.predict(Xte[a:b])
            for yi, pi in zip(yte[a:b], p):
                q = np.quantile(resid, min(1.0, max(0.0, 1 - alpha_t[0])))
                err = float(abs(yi - pi) > q)
                alpha_t[0] += cfg.aci_gamma * ((1 - cl) - err)
                resid.append(abs(yi - pi))
        backend = "fallback-aci"

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        _run_online(n_te, step, horizon, update, predict_block, pred, lo, hi)

    lo = np.where(np.isfinite(lo), lo, np.nan)
    hi = np.where(np.isfinite(hi), hi, np.nan)
    out = pd.DataFrame({"pred": pred, "lo": lo, "hi": hi}, index=X_te.index)
    m = _metrics(y_te, np.nan_to_num(lo, nan=-np.inf), np.nan_to_num(hi, nan=np.inf))
    m |= {"backend": backend, "infinite_bounds_share": float(np.isnan(lo).mean())}
    return out, m


def _run_online(n_te, step, horizon, update, predict_block, pred, lo, hi):
    for s in range(0, n_te, step):
        # en s solo se conocen los objetivos con índice <= s - 1 - horizon
        a, b = max(0, s - step - horizon), s - horizon
        if s > 0 and b > a:
            update(a, b)
        e = min(s + step, n_te)
        pred[s:e], lo[s:e], hi[s:e] = predict_block(s, e)


class _Rows:
    def __init__(self, df: pd.DataFrame):
        self.df = df

    def __getitem__(self, sl):
        return self.df.iloc[sl]


def rolling_coverage(y: pd.Series, band: pd.DataFrame, window: int = 60) -> pd.Series:
    c = ((y >= band["lo"].fillna(-np.inf)) & (y <= band["hi"].fillna(np.inf))).astype(float)
    return c.rolling(window).mean()
