"""Clustering de eventos de mercado con procesos de Hawkes (tick).

Eventos = rentabilidades extremas estandarizadas por la volatilidad GARCH
prevista el día anterior (|z_t| > umbral). Se separan en dos dimensiones
(caídas / subidas) y se ajusta un Hawkes bivariante con núcleo exponencial

    lambda_i(t) = mu_i + sum_j sum_{t_k^j < t} a_ij * beta * exp(-beta (t - t_k^j))

donde a_ij es la norma L1 del núcleo (número medio de eventos tipo i que
dispara un evento tipo j) y el radio espectral de A es el grado de endogeneidad.
La verosimilitud, la intensidad y la bondad de ajuste se calculan aquí, de forma
idéntica para el backend ``tick`` y para el fallback.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats

from . import backends
from .config import EventsConfig

log = logging.getLogger(__name__)
DIM_NAMES = ("down", "up")


def extract_events(r: pd.Series, sigma_t: pd.Series, threshold: float, seed: int = 7):
    """Devuelve (eventos por dimensión en días, DataFrame de flags diarios)."""
    z = (r / sigma_t).reindex(r.index)
    down = (z < -threshold).fillna(False).to_numpy()
    up = (z > threshold).fillna(False).to_numpy()
    rng = np.random.default_rng(seed)
    pos = np.arange(len(r), dtype=float)
    jit = rng.uniform(0.0, 1.0, size=len(r))       # instante dentro del día (desempata)
    times = [np.sort(pos[down] + jit[down]), np.sort(pos[up] + jit[up])]
    flags = pd.DataFrame({"z": z, "event_down": down, "event_up": up}, index=r.index)
    return times, flags


@dataclass
class _Precomp:
    types: np.ndarray        # tipo de cada evento (orden temporal global)
    times: np.ndarray
    S: np.ndarray            # (N, D) sum_k exp(-beta (t - t_k^j)) justo antes de cada evento
    C: np.ndarray            # (N, D) recuento de eventos tipo j anteriores
    comp_tail: np.ndarray    # (D,) sum_k (1 - exp(-beta (T - t_k^j)))
    T: float


def _precompute(events: list[np.ndarray], beta: float, T: float) -> _Precomp:
    D = len(events)
    times = np.concatenate(events)
    types = np.concatenate([np.full(len(e), i) for i, e in enumerate(events)])
    order = np.argsort(times, kind="stable")
    times, types = times[order], types[order]
    N = len(times)
    S, C = np.zeros((N, D)), np.zeros((N, D))
    s, c, last = np.zeros(D), np.zeros(D), 0.0
    for k in range(N):
        s *= np.exp(-beta * (times[k] - last))
        S[k], C[k] = s, c
        s[types[k]] += 1.0
        c[types[k]] += 1.0
        last = times[k]
    tail = np.array([np.sum(1 - np.exp(-beta * (T - e))) for e in events])
    return _Precomp(types, times, S, C, tail, T)


def loglik(mu: np.ndarray, A: np.ndarray, beta: float, pc: _Precomp) -> float:
    lam = mu[pc.types] + beta * np.einsum("nd,nd->n", A[pc.types], pc.S)
    if np.any(lam <= 0):
        return -np.inf
    return float(np.sum(np.log(lam)) - mu.sum() * pc.T - np.sum(A * pc.comp_tail[None, :]))


def _fit_mle(pc: _Precomp, beta: float, D: int) -> tuple[np.ndarray, np.ndarray]:
    n_i = np.bincount(pc.types, minlength=D)

    def nll(theta):
        mu, A = theta[:D], theta[D:].reshape(D, D)
        lam = mu[pc.types] + beta * np.einsum("nd,nd->n", A[pc.types], pc.S)
        lam = np.maximum(lam, 1e-12)
        f = -(np.sum(np.log(lam)) - mu.sum() * pc.T - np.sum(A * pc.comp_tail[None, :]))
        inv = 1.0 / lam
        g_mu = -(np.bincount(pc.types, weights=inv, minlength=D) - pc.T)
        g_A = np.zeros((D, D))
        for i in range(D):
            m = pc.types == i
            g_A[i] = -(beta * (inv[m, None] * pc.S[m]).sum(0) - pc.comp_tail)
        return f, np.concatenate([g_mu, g_A.ravel()])

    x0 = np.concatenate([np.maximum(n_i / pc.T * 0.5, 1e-4), np.full(D * D, 0.1)])
    bounds = [(1e-8, None)] * D + [(0.0, None)] * (D * D)
    res = optimize.minimize(nll, x0, jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x[:D], res.x[D:].reshape(D, D)


class HawkesModel:
    def __init__(self, cfg: EventsConfig | None = None, force_fallback: bool = False):
        self.cfg = cfg or EventsConfig()
        self.backend = "tick" if (backends.TICK.available and not force_fallback) else "fallback-mle"
        self.mu = self.A = None
        self.beta: float | None = None
        self.decay_scan: dict[float, float] = {}

    def fit(self, events: list[np.ndarray], T: float) -> "HawkesModel":
        D = len(events)
        if min(len(e) for e in events) < 5:
            raise ValueError("Muy pocos eventos para ajustar un Hawkes; baja el umbral.")
        best = (-np.inf, None, None, None)
        for beta in self.cfg.decays:
            pc = _precompute(events, beta, T)
            mu, A = self._fit_one(events, beta, T, pc, D)
            ll = loglik(mu, A, beta, pc)
            self.decay_scan[float(beta)] = ll
            if ll > best[0]:
                best = (ll, beta, mu, A)
        self.loglik_, self.beta, self.mu, self.A = best
        self.T = T
        self.n_events = [int(len(e)) for e in events]
        self.gof = self._goodness_of_fit(events, T)
        return self

    def _fit_one(self, events, beta, T, pc, D):
        if self.backend == "tick":
            try:
                from tick.hawkes import HawkesExpKern

                learner = HawkesExpKern(decays=float(beta), penalty="none", max_iter=1000,
                                         verbose=False)
                learner.fit([np.ascontiguousarray(e, dtype=float) for e in events])
                mu = np.maximum(np.asarray(learner.baseline, float), 1e-8)
                A = np.maximum(np.asarray(learner.adjacency, float), 0.0)
                return mu, A
            except Exception as e:  # tick puede fallar con pocos eventos
                log.warning("tick falló (%s); uso MLE propio para beta=%s", e, beta)
        return _fit_mle(pc, beta, D)

    # -------------------------------------------------------------- outputs
    @property
    def branching_ratio(self) -> float:
        return float(np.max(np.abs(np.linalg.eigvals(self.A))))

    def summary(self) -> dict:
        return {
            "backend": self.backend,
            "decay_beta_per_day": self.beta,
            "kernel_half_life_days": float(np.log(2) / self.beta),
            "baseline_mu": dict(zip(DIM_NAMES, self.mu.round(5).tolist())),
            "adjacency": {f"{DIM_NAMES[i]}<-{DIM_NAMES[j]}": round(float(self.A[i, j]), 4)
                          for i in range(len(self.mu)) for j in range(len(self.mu))},
            "branching_ratio": round(self.branching_ratio, 4),
            "n_events_train": dict(zip(DIM_NAMES, self.n_events)),
            "loglik": round(float(self.loglik_), 3),
            "decay_scan_loglik": {k: round(v, 3) for k, v in self.decay_scan.items()},
            "goodness_of_fit": self.gof,
        }

    def intensity_on_grid(self, events: list[np.ndarray], grid: np.ndarray) -> np.ndarray:
        """lambda_i(t) evaluada en ``grid`` incluyendo eventos con t_k <= t."""
        D, beta = len(events), self.beta
        out = np.empty((len(grid), D))
        for j, e in enumerate(events):
            s, k, last = 0.0, 0, 0.0
            col = np.empty(len(grid))
            for g_i, g in enumerate(grid):
                while k < len(e) and e[k] <= g:
                    s = s * np.exp(-beta * (e[k] - last)) + 1.0
                    last = e[k]
                    k += 1
                col[g_i] = s * np.exp(-beta * (g - last)) if k else 0.0
            out[:, j] = col
        return self.mu[None, :] + beta * out @ self.A.T

    def _goodness_of_fit(self, events, T) -> dict:
        """Teorema de cambio de tiempo: los incrementos del compensador ~ Exp(1)."""
        pc = _precompute(events, self.beta, T)
        res = {}
        for i, name in enumerate(DIM_NAMES[: len(events)]):
            m = pc.types == i
            lam_int = self.mu[i] * pc.times[m] + (self.A[i][None, :] * (pc.C[m] - pc.S[m])).sum(1)
            incr = np.diff(np.concatenate([[0.0], lam_int]))
            ks = stats.kstest(incr, "expon")
            res[name] = {"ks_stat": round(float(ks.statistic), 4), "ks_pvalue": round(float(ks.pvalue), 4),
                         "mean_increment": round(float(incr.mean()), 4)}
        return res
