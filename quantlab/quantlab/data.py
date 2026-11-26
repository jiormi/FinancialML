"""Carga de datos y generador sintético.

El pipeline trabaja con una serie diaria de log-rentabilidades indexada por fecha.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_prices(path: str | Path, date_col: str = "date", price_col: str = "close") -> pd.Series:
    """Lee un CSV/Parquet de precios y devuelve log-rentabilidades diarias."""
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix in {".parquet", ".pq"} else pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    dcol = cols.get(date_col.lower(), date_col)
    pcol = cols.get(price_col.lower(), price_col)
    s = (df[[dcol, pcol]].dropna()
         .assign(**{dcol: lambda d: pd.to_datetime(d[dcol])})
         .set_index(dcol)[pcol].sort_index().astype(float))
    s = s[~s.index.duplicated(keep="last")]
    r = np.log(s).diff().dropna()
    r.name = "ret"
    return r


def load_yahoo(ticker: str, start: str = "2005-01-01") -> pd.Series:
    """Descarga precios con yfinance (opcional: ``pip install yfinance``)."""
    import yfinance as yf  # import perezoso: dependencia opcional

    px = yf.download(ticker, start=start, auto_adjust=True, progress=False)["Close"]
    if isinstance(px, pd.DataFrame):
        px = px.iloc[:, 0]
    r = np.log(px).diff().dropna()
    r.name = "ret"
    return r


def synthetic_returns(n: int = 3000, seed: int = 42) -> pd.Series:
    """Rentabilidades diarias con volatilidad GJR-GARCH-t y saltos auto-excitados.

    Los saltos siguen una intensidad tipo Hawkes discreta (cada salto aumenta la
    probabilidad de saltos en los días siguientes), así que hay estructura real
    para los cuatro módulos: clustering de volatilidad (arch), clustering de
    eventos (tick), relación no lineal entre predictores y objetivo (PySR) e
    incertidumbre heterocedástica (MAPIE).
    """
    rng = np.random.default_rng(seed)
    omega, alpha, gamma, beta, nu = 0.02, 0.05, 0.08, 0.88, 6.0
    mu_j, a_j, decay_j = 0.006, 0.25, 0.4     # base, excitación, decaimiento diario
    sigma2 = omega / (1 - alpha - gamma / 2 - beta)
    excite = 0.0
    r = np.empty(n)
    for t in range(n):
        eps = rng.standard_t(nu) * np.sqrt((nu - 2) / nu)
        lam = mu_j + excite
        jump = 0.0
        if rng.random() < 1 - np.exp(-lam):
            jump = rng.choice([-1.0, 1.0], p=[0.7, 0.3]) * rng.uniform(3.0, 7.0)          # saltos grandes, sesgados a la baja
            excite += a_j
        excite *= np.exp(-decay_j)
        r[t] = 0.05 + np.sqrt(sigma2) * eps + jump
        e = np.sqrt(sigma2) * eps          # los saltos no alimentan el GARCH
        sigma2 = omega + (alpha + gamma * (e < 0)) * e ** 2 + beta * sigma2
        sigma2 = min(sigma2, 50.0)
    idx = pd.bdate_range("2014-01-01", periods=n)
    return pd.Series(r / 100.0, index=idx, name="ret")   # en tanto por uno
