"""Tests rápidos: recuperación de parámetros de los fallbacks y pipeline completo."""
import numpy as np
import pandas as pd
import pytest

from quantlab.config import PipelineConfig
from quantlab.data import synthetic_returns
from quantlab.events import HawkesModel
from quantlab.pipeline import ResearchPipeline
from quantlab.volatility import VolatilityModel


def _simulate_hawkes(mu, A, beta, T, seed=0):
    """Simulación de Ogata para un Hawkes multivariante con núcleo exponencial."""
    rng = np.random.default_rng(seed)
    D = len(mu)
    t, S = 0.0, np.zeros(D)
    ev = [[] for _ in range(D)]
    while True:
        lam_bar = mu.sum() + beta * (A @ S).sum()
        w = rng.exponential(1 / lam_bar)
        t += w
        if t > T:
            break
        S *= np.exp(-beta * w)
        lam = mu + beta * A @ S
        u = rng.random() * lam_bar
        if u < lam.sum():
            i = int(np.searchsorted(np.cumsum(lam), u))
            ev[i].append(t)
            S[i] += 1
    return [np.array(e) for e in ev]


def test_hawkes_fallback_recovers_parameters():
    mu, A, beta = np.array([0.2, 0.1]), np.array([[0.4, 0.1], [0.2, 0.3]]), 1.0
    ev = _simulate_hawkes(mu, A, beta, T=4000.0)
    from quantlab.config import EventsConfig

    hm = HawkesModel(EventsConfig(decays=(0.5, 1.0, 2.0)), force_fallback=True).fit(ev, T=4000.0)
    assert hm.beta == 1.0
    np.testing.assert_allclose(hm.mu, mu, atol=0.05)
    np.testing.assert_allclose(hm.A, A, atol=0.1)
    assert all(g["ks_pvalue"] > 0.01 for g in hm.gof.values())


def test_garch_fallback_recovers_persistence():
    rng = np.random.default_rng(1)
    n, w, a, b = 6000, 0.05, 0.08, 0.9
    s2, r = w / (1 - a - b), np.empty(n)
    for t in range(n):
        r[t] = np.sqrt(s2) * rng.standard_normal()
        s2 = w + a * r[t] ** 2 + b * s2
    r = pd.Series(r / 100, index=pd.bdate_range("2000-01-03", periods=n))
    from quantlab.config import VolatilityConfig

    vm = VolatilityModel(VolatilityConfig(o=0), force_fallback=True).fit(r, last_obs=n, horizon=5)
    assert abs(vm.params["alpha"] + vm.params["beta"] - 0.98) < 0.02
    v = vm.one_step_variance()
    assert v.notna().all() and (v > 0).all()


@pytest.mark.parametrize("fallback", [("arch", "tick", "pysr", "mapie"), ()])
def test_pipeline_end_to_end(fallback):
    cfg = PipelineConfig()
    cfg.uncertainty.n_resamplings = 5
    cfg.uncertainty.update_every = 20
    cfg.volatility.bootstrap_reps = 100
    cfg.symbolic.niterations = 5
    res = ResearchPipeline(cfg, force_fallback=fallback).run(synthetic_returns(1500, seed=3))
    s = res.summary
    assert set(s["forecast_oos"]) == {"garch", "har", "har_garch_hawkes", "gbm", "symbolic"}
    for k, u in s["uncertainty"].items():
        assert 0.6 < u["coverage"] <= 1.0, k
    # sin look-ahead: el test empieza después del final del train
    assert res.oos.index.min() > pd.Timestamp(s["sample"]["train_end"])
