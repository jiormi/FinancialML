"""Econometría de volatilidad (arch).

Ajusta un GJR-GARCH(p,o,q) con innovaciones t de Student **solo con datos de
entrenamiento** y filtra la varianza condicional en toda la muestra con los
parámetros congelados, así las previsiones fuera de muestra no usan el futuro.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, signal, special

from . import backends
from .config import VolatilityConfig

log = logging.getLogger(__name__)


class VolatilityModel:
    def __init__(self, cfg: VolatilityConfig | None = None, force_fallback: bool = False):
        self.cfg = cfg or VolatilityConfig()
        self.backend = "arch" if (backends.ARCH.available and not force_fallback) else "fallback-scipy"
        self.params: dict[str, float] = {}
        self.diagnostics: dict = {}
        self._var_fc: pd.DataFrame | None = None   # varianzas t+1..t+h previstas en t

    # ------------------------------------------------------------------ fit
    def fit(self, r: pd.Series, last_obs: int, horizon: int) -> "VolatilityModel":
        y = r * self.cfg.scale
        if self.backend == "arch":
            self._fit_arch(y, last_obs, horizon)
        else:
            self._fit_fallback(y, last_obs, horizon)
        a, g, b = self.params.get("alpha", 0), self.params.get("gamma", 0), self.params.get("beta", 0)
        pers = a + g / 2 + b
        self.diagnostics["persistence"] = float(pers)
        self.diagnostics["half_life_days"] = float(np.log(0.5) / np.log(pers)) if 0 < pers < 1 else np.inf
        return self

    def _fit_arch(self, y: pd.Series, last_obs: int, horizon: int) -> None:
        from arch import arch_model

        c = self.cfg
        am = arch_model(y, mean="Constant", vol="GARCH", p=c.p, o=c.o, q=c.q, dist=c.dist)
        res = am.fit(last_obs=last_obs, disp="off", show_warning=False)
        self._res = res
        # nombres de arch -> nombres canónicos
        ren = {"mu": "mu", "omega": "omega", "alpha[1]": "alpha", "gamma[1]": "gamma",
               "beta[1]": "beta", "nu": "nu"}
        self.params = {ren.get(k, k): float(v) for k, v in res.params.items()}
        fc = res.forecast(horizon=horizon, start=0, reindex=True)
        self._var_fc = fc.variance / c.scale**2
        self.diagnostics.update(loglik=float(res.loglikelihood), aic=float(res.aic), bic=float(res.bic))
        try:
            lm = res.arch_lm_test(lags=10, standardized=True)
            self.diagnostics["arch_lm_std_resid_pvalue"] = float(lm.pval)
        except Exception as e:  # pragma: no cover
            log.debug("arch_lm_test falló: %s", e)

    def _fit_fallback(self, y: pd.Series, last_obs: int, horizon: int) -> None:
        if (self.cfg.p, self.cfg.q) != (1, 1):
            warnings.warn("El fallback solo implementa GJR-GARCH(1,o,1); se ignora p/q.")
        use_gjr = self.cfg.o > 0
        x = y.to_numpy()
        xt = x[:last_obs]
        p = _fit_gjr_t(xt, use_gjr)
        self.params = p
        s2 = _gjr_filter(x, p, backcast=np.var(xt))       # sigma2_t | t-1, t = 0..n
        # s2 tiene n+1 elementos: el último es la previsión para n
        one_step = s2[1:]                                  # previsión hecha en t para t+1
        a, g, b, w = p["alpha"], p["gamma"], p["beta"], p["omega"]
        pers = a + g / 2 + b
        cols = {}
        f = one_step.copy()
        for h in range(1, horizon + 1):
            cols[f"h.{h}"] = f
            f = w + pers * f
        self._var_fc = pd.DataFrame(cols, index=y.index) / self.cfg.scale**2
        nll = _gjr_t_nll(_pack(p, use_gjr), xt, use_gjr)
        k = 5 + use_gjr
        self.diagnostics.update(loglik=float(-nll), aic=float(2 * nll + 2 * k),
                                bic=float(2 * nll + k * np.log(len(xt))))

    # ------------------------------------------------------------ outputs
    def one_step_variance(self) -> pd.Series:
        """sigma^2_{t+1|t} (en unidades de rentabilidad^2), indexado por t."""
        return self._var_fc.iloc[:, 0].rename("garch_var_1")

    def conditional_vol(self, r: pd.Series) -> pd.Series:
        """sigma_{t|t-1}: volatilidad del día t conocida al cierre de t-1."""
        return np.sqrt(self.one_step_variance().shift(1)).reindex(r.index).rename("sigma_t")

    def mean_variance_forecast(self, horizon: int) -> pd.Series:
        """Varianza media prevista para t+1..t+h (benchmark GARCH)."""
        return self._var_fc.iloc[:, :horizon].mean(axis=1).rename(f"garch_var_{horizon}")


# ---------------------------------------------------------------------------
# Fallback: GJR-GARCH(1,1)-t por máxima verosimilitud con scipy
# ---------------------------------------------------------------------------
def _gjr_filter(x: np.ndarray, p: dict, backcast: float) -> np.ndarray:
    e = x - p["mu"]
    shock = (p["alpha"] + p["gamma"] * (e < 0)) * e**2
    drive = p["omega"] + shock                     # entra en sigma2_{t+1}
    zi = signal.lfiltic([1.0], [1.0, -p["beta"]], y=[backcast])
    s2_next, _ = signal.lfilter([1.0], [1.0, -p["beta"]], drive, zi=zi)
    return np.concatenate([[backcast], s2_next])


def _unpack(theta: np.ndarray, use_gjr: bool) -> dict:
    mu, lw = theta[0], theta[1]
    a = special.expit(theta[2]) * 0.5
    g = special.expit(theta[3]) * 0.5 if use_gjr else 0.0
    b = special.expit(theta[-2])
    nu = 2.05 + np.exp(theta[-1])
    return {"mu": mu, "omega": np.exp(lw), "alpha": a, "gamma": g, "beta": b, "nu": nu}


def _pack(p: dict, use_gjr: bool) -> np.ndarray:
    th = [p["mu"], np.log(p["omega"]), special.logit(p["alpha"] / 0.5)]
    if use_gjr:
        th.append(special.logit(max(p["gamma"], 1e-6) / 0.5))
    th += [special.logit(p["beta"]), np.log(p["nu"] - 2.05)]
    return np.array(th)


def _gjr_t_nll(theta: np.ndarray, x: np.ndarray, use_gjr: bool) -> float:
    p = _unpack(theta, use_gjr)
    if p["alpha"] + p["gamma"] / 2 + p["beta"] >= 0.9999:
        return 1e10
    s2 = _gjr_filter(x, p, np.var(x))[:-1]
    nu = p["nu"]
    z2 = (x - p["mu"]) ** 2 / s2
    ll = (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
          - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(z2 / (nu - 2)))
    v = -np.sum(ll)
    return float(v) if np.isfinite(v) else 1e10


def _fit_gjr_t(x: np.ndarray, use_gjr: bool) -> dict:
    v = np.var(x)
    p0 = {"mu": float(np.mean(x)), "omega": 0.05 * v, "alpha": 0.05,
          "gamma": 0.05, "beta": 0.88, "nu": 8.0}
    res = optimize.minimize(_gjr_t_nll, _pack(p0, use_gjr), args=(x, use_gjr), method="L-BFGS-B")
    if not res.success:
        res = optimize.minimize(_gjr_t_nll, res.x, args=(x, use_gjr), method="Nelder-Mead",
                                options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
    return {k: float(v) for k, v in _unpack(res.x, use_gjr).items()}
