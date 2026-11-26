"""Orquestador: encadena los cuatro bloques en un flujo de investigación.

    rentabilidades
        │
        ├─ arch  ── GJR-GARCH-t (solo train) ──► sigma_{t|t-1}, previsión de varianza h días
        │                                         tests ADF/KPSS, ARCH-LM, IC bootstrap
        ├─ tick  ── eventos |z|>umbral ──► Hawkes bivariante (caídas/subidas)
        │                                   endogeneidad, KS del compensador, intensidad diaria
        ├─ features (HAR + GARCH + Hawkes) ──► objetivo log RV(t+1..t+h)
        ├─ PySR  ── fórmula cerrada objetivo = f(predictores)
        ├─ modelos (GARCH, HAR, HAR+Hawkes, GBM, simbólico) ──► test SPA vs GARCH (arch)
        └─ MAPIE ── intervalos split conformal + ACI, cobertura fuera de muestra
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from . import backends
from .config import PipelineConfig
from .events import HawkesModel, extract_events
from .features import ALL_COLS, HAR_COLS, build_dataset, time_split
from .hypothesis import bootstrap_ci, spa_test, unit_root_tests
from .symbolic import SymbolicModel
from .uncertainty import aci_conformal, split_conformal
from .volatility import VolatilityModel

log = logging.getLogger(__name__)
TRADING_DAYS = 252


@dataclass
class ResearchResults:
    summary: dict
    daily: pd.DataFrame            # rentabilidades, sigma, eventos, intensidades
    oos: pd.DataFrame              # objetivo y predicciones fuera de muestra
    bands: dict[str, pd.DataFrame] # intervalos conformales por método
    equations: pd.DataFrame        # frente de Pareto de la regresión simbólica
    timings: dict = field(default_factory=dict)


class ResearchPipeline:
    def __init__(self, cfg: PipelineConfig | None = None, force_fallback: tuple[str, ...] = ()):
        self.cfg = cfg or PipelineConfig()
        self.ff = set(force_fallback)

    def run(self, r: pd.Series) -> ResearchResults:
        c, h, T = self.cfg, self.cfg.horizon, {}
        r = r.dropna().astype(float)
        n = len(r)
        cut = int(n * (1 - c.test_fraction))
        log.info("Muestra: %d días; train hasta %s, test desde %s", n, r.index[cut - 1].date(), r.index[cut].date())

        # 1) Volatilidad -------------------------------------------------------
        t0 = time.perf_counter()
        vm = VolatilityModel(c.volatility, force_fallback="arch" in self.ff).fit(r, last_obs=cut, horizon=h)
        sigma_t = vm.conditional_vol(r)
        garch_var_h = vm.mean_variance_forecast(h)
        rt = r.iloc[:cut]
        reps = c.volatility.bootstrap_reps
        stats_block = {
            "ann_vol": bootstrap_ci(rt, lambda a: a.std() * np.sqrt(TRADING_DAYS), reps=reps, seed=c.seed),
            "sharpe": bootstrap_ci(rt, lambda a: a.mean() / a.std() * np.sqrt(TRADING_DAYS), reps=reps, seed=c.seed),
        }
        T["volatility"] = time.perf_counter() - t0

        # 2) Eventos / Hawkes ----------------------------------------------------
        t0 = time.perf_counter()
        ev_all, flags = extract_events(r, sigma_t, c.events.threshold, c.events.jitter_seed)
        ev_train = [e[e < cut] for e in ev_all]
        hm = HawkesModel(c.events, force_fallback="tick" in self.ff).fit(ev_train, T=float(cut))
        grid = np.arange(n, dtype=float) + 1.0                   # cierre del día t
        intensity = hm.intensity_on_grid(ev_all, grid)
        T["hawkes"] = time.perf_counter() - t0

        # 3) Dataset -------------------------------------------------------------
        eps = 0.01 * float(np.mean(rt**2))
        df = build_dataset(r, garch_var_h, intensity, h, eps)
        train, test = time_split(df, cut, h)
        X_tr, y_tr, X_te, y_te = train[ALL_COLS], train["target"], test[ALL_COLS], test["target"]

        # 4) Modelos -------------------------------------------------------------
        t0 = time.perf_counter()
        preds = pd.DataFrame(index=test.index)
        bias = float((y_tr - X_tr["log_garch"]).mean())             # corrección de Jensen en log
        preds["garch"] = X_te["log_garch"] + bias
        har = LinearRegression().fit(X_tr[HAR_COLS], y_tr)
        preds["har"] = har.predict(X_te[HAR_COLS])
        harx = LinearRegression().fit(X_tr, y_tr)
        preds["har_garch_hawkes"] = harx.predict(X_te)
        gbm = _gbm(c.seed)
        gbm.fit(X_tr, y_tr)
        preds["gbm"] = gbm.predict(X_te)
        T["models"] = time.perf_counter() - t0

        # 5) Regresión simbólica (ajustada en la parte "fit" del train para poder
        #    calibrarla después sin reutilizar datos) -------------------------------
        t0 = time.perf_counter()
        n_cal = int(len(X_tr) * c.uncertainty.calib_fraction)
        X_fit, y_fit = X_tr.iloc[: len(X_tr) - n_cal - h], y_tr.iloc[: len(X_tr) - n_cal - h]
        sym = SymbolicModel(c.symbolic, force_fallback="pysr" in self.ff).fit(X_fit, y_fit)
        preds["symbolic"] = sym.predict(X_te)
        T["symbolic"] = time.perf_counter() - t0

        # 6) Evaluación + SPA -------------------------------------------------------
        sq = preds.rsub(y_te, axis=0) ** 2
        rv = test["realized_var"]
        qlike = pd.DataFrame({m: _qlike(rv, np.exp(preds[m])) for m in preds})
        model_cols = [m for m in preds if m != "garch"]
        spa = spa_test(sq["garch"], sq[model_cols], block_size=2 * h, reps=reps, seed=c.seed)
        oos_table = pd.DataFrame({
            "mse_log": sq.mean(), "qlike": qlike.mean(),
            "r2_log": 1 - sq.sum() / ((y_te - y_te.mean()) ** 2).sum(),
        }).sort_values("mse_log")

        # 7) Incertidumbre ---------------------------------------------------------
        t0 = time.perf_counter()
        fb = "mapie" in self.ff
        U = c.uncertainty
        bands, unc = {}, {}
        bands["gbm_split"], unc["gbm_split"] = split_conformal(_gbm(c.seed), X_tr, y_tr, X_te, y_te, U, h, force_fallback=fb)
        bands["linear_split"], unc["linear_split"] = split_conformal(LinearRegression(), X_tr, y_tr, X_te, y_te, U, h, force_fallback=fb)
        bands["symbolic_split"], unc["symbolic_split"] = split_conformal(sym, X_tr, y_tr, X_te, y_te, U, h, prefit=True, force_fallback=fb)
        bands["linear_aci"], unc["linear_aci"] = aci_conformal(LinearRegression(), X_tr, y_tr, X_te, y_te, U, h, c.seed, force_fallback=fb)
        bands["gbm_aci"], unc["gbm_aci"] = aci_conformal(_gbm(c.seed), X_tr, y_tr, X_te, y_te, U, h, c.seed, force_fallback=fb)
        T["uncertainty"] = time.perf_counter() - t0

        # ------------------------------------------------------------------ salida
        daily = pd.DataFrame({"ret": r, "sigma_t": sigma_t}).join(flags[["z", "event_down", "event_up"]])
        daily["hawkes_down"], daily["hawkes_up"] = intensity[:, 0], intensity[:, 1]
        oos = pd.concat([y_te.rename("target"), rv, preds], axis=1)

        summary = {
            "backends": backends.report(),
            "backends_used": {"volatility": vm.backend, "hawkes": hm.backend,
                              "symbolic": sym.backend_, "uncertainty": unc["gbm_split"]["backend"]},
            "sample": {"n_days": n, "start": str(r.index[0].date()), "end": str(r.index[-1].date()),
                       "train_end": str(r.index[cut - 1].date()), "test_start": str(r.index[cut].date()),
                       "n_train_rows": len(train), "n_test_rows": len(test), "horizon_days": h},
            "volatility": {"params": {k: round(v, 5) for k, v in vm.params.items()},
                           "diagnostics": vm.diagnostics, "bootstrap": stats_block},
            "target_unit_root": unit_root_tests(y_tr),
            "hawkes": hm.summary(),
            "symbolic": {"expression": sym.expression_, "backend": sym.backend_,
                         "complexity": sym.selected_complexity_},
            "forecast_oos": oos_table.round(5).to_dict(orient="index"),
            "linear_coefficients": dict(zip(ALL_COLS, np.round(harx.coef_, 4).tolist())),
            "spa_vs_garch": spa,
            "uncertainty": unc,
            "config": c.to_dict(),
        }
        return ResearchResults(summary, daily, oos, bands, sym.equations_, T)


def _gbm(seed: int) -> HistGradientBoostingRegressor:
    # Restricción monótona creciente en todos los predictores (más varianza/intensidad
    # hoy => más varianza futura). Sin ella el GBM usa la cola casi constante de la
    # intensidad de Hawkes como "reloj" del régimen y sobreajusta: en el sintético el
    # MSE fuera de muestra pasa de ~1.8 a ~0.97.
    return HistGradientBoostingRegressor(max_iter=250, learning_rate=0.04, max_leaf_nodes=15,
                                         min_samples_leaf=50, l2_regularization=1.0,
                                         monotonic_cst=[1] * len(ALL_COLS), random_state=seed)


def _qlike(rv: pd.Series, f: pd.Series) -> pd.Series:
    ratio = rv / f
    return ratio - np.log(ratio) - 1
