"""Descubrimiento de relaciones funcionales (PySR).

Busca una expresión cerrada y_t ≈ f(predictores) en lugar de fijar la forma
funcional a mano. Con PySR se obtiene el frente de Pareto completo
(complejidad vs. pérdida). Sin PySR/Julia se usa un fallback de regresión
dispersa sobre una biblioteca de términos (estilo SINDy/STLSQ), que solo puede
encontrar combinaciones lineales de términos predefinidos: sirve para probar
el pipeline, no sustituye a la búsqueda genética de PySR.
"""
from __future__ import annotations

import inspect
import itertools
import logging
import tempfile

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

from . import backends
from .config import SymbolicConfig

log = logging.getLogger(__name__)


class SymbolicModel(RegressorMixin, BaseEstimator):
    def __init__(self, cfg: SymbolicConfig | None = None, force_fallback: bool = False):
        self.cfg = cfg
        self.force_fallback = force_fallback

    # sklearn necesita que __init__ solo guarde parámetros
    @property
    def _cfg(self) -> SymbolicConfig:
        return self.cfg or SymbolicConfig()

    def fit(self, X: pd.DataFrame, y):
        X = pd.DataFrame(X)
        y = np.asarray(y, float)
        self.feature_names_ = list(X.columns)
        c = self._cfg
        if len(X) > c.max_rows:                                     # submuestra uniforme en el tiempo
            idx = np.linspace(0, len(X) - 1, c.max_rows).astype(int)
            X, y = X.iloc[idx], y[idx]
        use_pysr = backends.PYSR.available and not self.force_fallback
        self.backend_ = "pysr" if use_pysr else "fallback-stlsq"
        if use_pysr:
            self._fit_pysr(X, y)
        else:
            self._fit_stlsq(X, y)
        return self

    def predict(self, X):
        X = pd.DataFrame(X, columns=self.feature_names_)
        if self.backend_ == "pysr":
            return np.asarray(self.model_.predict(X), float)
        Phi = self._library(X)[self.terms_].to_numpy()
        return self.intercept_ + Phi @ self.coef_

    # ----------------------------------------------------------------- PySR
    def _fit_pysr(self, X: pd.DataFrame, y: np.ndarray) -> None:
        from pysr import PySRRegressor

        c = self._cfg
        kw = dict(
            niterations=c.niterations, maxsize=c.maxsize,
            binary_operators=list(c.binary_operators), unary_operators=list(c.unary_operators),
            model_selection="best", random_state=c.random_state,
            deterministic=True, parallelism="serial", progress=False, verbosity=0,
            nested_constraints={op: {"exp": 0, "log": 0} for op in ("exp", "log")
                                if op in c.unary_operators},
        )
        params = inspect.signature(PySRRegressor.__init__).parameters
        if "output_directory" in params:
            kw["output_directory"] = tempfile.mkdtemp(prefix="pysr_")
        kw = {k: v for k, v in kw.items() if k in params}   # robusto entre versiones de PySR
        self.model_ = PySRRegressor(**kw)
        self.model_.fit(X.to_numpy(), y, variable_names=self.feature_names_)
        eq = self.model_.equations_
        self.equations_ = eq[["complexity", "loss", "equation"]].copy()
        self.expression_ = str(self.model_.sympy())
        self.selected_complexity_ = int(self.model_.get_best()["complexity"])

    # ------------------------------------------------------------- fallback
    def _library(self, X: pd.DataFrame) -> pd.DataFrame:
        lib = {}
        for col in X.columns:
            x = X[col].to_numpy(float)
            lib[col] = x
            lib[f"{col}^2"] = x**2
            lib[f"sqrt(|{col}|)"] = np.sqrt(np.abs(x))
            lib[f"log(1+|{col}|)"] = np.log1p(np.abs(x))
        for a, b in itertools.combinations(X.columns, 2):
            lib[f"{a}*{b}"] = X[a].to_numpy(float) * X[b].to_numpy(float)
        return pd.DataFrame(lib, index=X.index)

    def _fit_stlsq(self, X: pd.DataFrame, y: np.ndarray) -> None:
        L = self._library(X)
        mu, sd = L.mean(), L.std().replace(0, 1.0)
        Z = ((L - mu) / sd).to_numpy()
        n = len(y)
        cut = int(n * 0.75)                                   # validación cronológica
        front = []
        for tol in np.geomspace(1e-3, 0.5, 25):
            active = self._stlsq(Z[:cut], y[:cut], tol)
            if not active.any():
                continue
            beta, b0 = _ols(Z[:cut][:, active], y[:cut])
            val = float(np.mean((y[cut:] - b0 - Z[cut:][:, active] @ beta) ** 2))
            front.append((int(active.sum()), val, active))
        # frente de Pareto: mejor pérdida por complejidad
        best_by_k: dict[int, tuple[float, np.ndarray]] = {}
        for k, val, act in front:
            if k not in best_by_k or val < best_by_k[k][0]:
                best_by_k[k] = (val, act)
        ks = sorted(best_by_k)
        best_val = min(v for v, _ in best_by_k.values())
        k_star = next(k for k in ks if best_by_k[k][0] <= best_val * 1.01)
        rows = []
        for k in ks:
            act = best_by_k[k][1]
            beta, b0 = _ols(Z[:, act], y)
            coef, inter = self._unscale(beta, b0, act, mu, sd)
            rows.append({"complexity": k, "loss": best_by_k[k][0],
                         "equation": _fmt(inter, coef, L.columns[act])})
            if k == k_star:
                self.terms_ = list(L.columns[act])
                self.coef_, self.intercept_ = coef, inter
        self.equations_ = pd.DataFrame(rows)
        self.expression_ = _fmt(self.intercept_, self.coef_, self.terms_)
        self.selected_complexity_ = int(k_star)

    @staticmethod
    def _stlsq(Z, y, tol, iters=10):
        active = np.ones(Z.shape[1], bool)
        for _ in range(iters):
            beta, _ = _ols(Z[:, active], y, ridge=1e-3)
            full = np.zeros(Z.shape[1])
            full[active] = beta
            new = np.abs(full) >= tol * np.abs(full).max()
            if (new == active).all():
                break
            active = new
        return active

    @staticmethod
    def _unscale(beta, b0, act, mu, sd):
        s, m = sd.to_numpy()[act], mu.to_numpy()[act]
        coef = beta / s
        return coef, float(b0 - np.sum(coef * m))


def _ols(Z, y, ridge=1e-6):
    Zc = np.column_stack([np.ones(len(Z)), Z])
    reg = ridge * np.eye(Zc.shape[1])
    reg[0, 0] = 0
    w = np.linalg.solve(Zc.T @ Zc + reg * len(y), Zc.T @ y)
    return w[1:], w[0]


def _fmt(intercept, coef, names) -> str:
    parts = [f"{intercept:.4g}"]
    for c, n in zip(coef, names):
        parts.append(f"{'+' if c >= 0 else '-'} {abs(c):.4g}·{n}")
    return " ".join(parts)
