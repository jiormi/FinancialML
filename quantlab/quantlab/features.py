"""Construcción del objetivo y de la matriz de predictores (sin look-ahead).

Objetivo (en t):  y_t = log( mean_{k=1..h} r_{t+k}^2 + eps )
Predictores (conocidos al cierre de t):
    log_garch   log de la varianza media prevista por el GARCH para t+1..t+h
    log_rv1/5/22  log de la varianza realizada diaria, semanal y mensual (HAR)
    hawkes_down / hawkes_up  intensidad de Hawkes de caídas / subidas extremas
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HAR_COLS = ["log_rv1", "log_rv5", "log_rv22"]
HAWKES_COLS = ["hawkes_down", "hawkes_up"]
ALL_COLS = ["log_garch", *HAR_COLS, *HAWKES_COLS]


def build_dataset(r: pd.Series, garch_var_h: pd.Series, hawkes_int: np.ndarray | None,
                  horizon: int, eps: float) -> pd.DataFrame:
    r2 = r**2
    fwd = r2[::-1].rolling(horizon).mean()[::-1].shift(-1)       # media de t+1..t+h
    df = pd.DataFrame(index=r.index)
    df["target"] = np.log(fwd + eps)
    df["log_garch"] = np.log(garch_var_h.reindex(r.index) + eps)
    df["log_rv1"] = np.log(r2 + eps)
    df["log_rv5"] = np.log(r2.rolling(5).mean() + eps)
    df["log_rv22"] = np.log(r2.rolling(22).mean() + eps)
    if hawkes_int is not None:
        df["hawkes_down"] = hawkes_int[:, 0]
        df["hawkes_up"] = hawkes_int[:, 1]
    df["realized_var"] = fwd                                       # para QLIKE
    return df


def time_split(df: pd.DataFrame, cut: int, horizon: int):
    """Train = filas cuyo objetivo termina antes de ``cut``; test = filas desde ``cut``.

    ``cut`` es la posición del primer día fuera de muestra (la misma que usan el
    GARCH y el Hawkes), así ningún objetivo de train solapa con el periodo test.
    """
    train = df.iloc[: cut - horizon].dropna()
    test = df.iloc[cut:].dropna()
    return train, test
