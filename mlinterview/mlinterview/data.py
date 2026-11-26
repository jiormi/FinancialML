"""Datos sintéticos con la verdad conocida (reproducibles con `seed`).

Se usan datos inventados a propósito: así sabemos qué variables importan de verdad, qué
forma tiene cada efecto y cuál es la prevalencia exacta, y los tests pueden comprobar que
cada técnica hace lo que dice la respuesta de entrevista. No hay datos reales ni de
clientes aquí.
"""
import numpy as np
import pandas as pd

RARE_EVENT_FEATURES = ["txn_velocity", "amount_z", "night_share", "price_vol",
                       "noise_0", "noise_1", "noise_2", "noise_3"]


def make_rare_event(n=20000, prevalence=0.05, style="shift", seed=0):
    """Evento raro (impago, fraude, día de crisis) con `prevalence` exacta de positivos.

    style="shift":   los positivos tienen la media desplazada en 3 variables (señal clásica)
                     y mayor varianza en `price_vol`; el resto es ruido.
    style="outlier": los positivos tienen media 0 pero colas muy pesadas (std 3 frente a 1)
                     en las 4 variables informativas: un modelo lineal no los ve, pero un
                     detector de anomalías sí (pregunta 1: "si es extremadamente raro...").
    Devuelve (X: DataFrame, y: ndarray de 0/1).
    """
    if not 0 < prevalence < 0.5:
        raise ValueError("prevalence debe estar en (0, 0.5)")
    if style not in ("shift", "outlier"):
        raise ValueError("style debe ser 'shift' u 'outlier'")
    rng = np.random.default_rng(seed)
    n_pos = int(round(n * prevalence))
    y = np.zeros(n, dtype=int)
    y[:n_pos] = 1
    y = rng.permutation(y)
    pos = y == 1
    X = rng.normal(size=(n, len(RARE_EVENT_FEATURES)))
    if style == "shift":
        X[pos, 0] += 1.4          # txn_velocity: la más informativa
        X[pos, 1] += 1.0          # amount_z
        X[pos, 2] += 0.6          # night_share: señal débil
        X[pos, 3] *= 2.0          # price_vol: misma media, más varianza
    else:
        X[pos, :4] *= 3.0
    return pd.DataFrame(X, columns=RARE_EVENT_FEATURES), y


VALUATION_FEATURES = ["surface_m2", "rooms", "age_years", "dist_center_km", "floor", "elevator"]


def make_valuation(n=3000, noise=12000.0, seed=0):
    """Tasación de viviendas (€) con efectos de forma conocida:

      surface_m2      lineal creciente (1.500 €/m²)
      age_years       decreciente y convexa
      dist_center_km  decreciente con decaimiento exponencial
      floor x elevator  interacción suave (un piso alto sin ascensor resta)
      rooms           depende de la superficie (variable correlacionada)

    Es casi aditiva: un modelo aditivo (GAM) la aproxima bien, y una interacción suave
    deja algo de margen a un boosting. Devuelve (X: DataFrame, y: Series de precios).
    """
    rng = np.random.default_rng(seed)
    surface = rng.uniform(30, 250, n)
    rooms = np.clip(np.round(surface / 45 + rng.normal(0, 0.7, n)), 1, 8)
    age = rng.uniform(0, 80, n)
    dist = np.clip(rng.gamma(2.0, 3.0, n), 0.3, 30)
    floor = rng.integers(0, 16, n)
    elevator = rng.integers(0, 2, n)
    price = (60000
             + 1500 * surface
             - 300 * age - 8 * age ** 2
             + 150000 * np.exp(-dist / 4)
             + 2500 * floor * elevator - 1200 * floor * (1 - elevator)
             + 2000 * rooms
             + rng.normal(0, noise, n))
    X = pd.DataFrame({"surface_m2": surface, "rooms": rooms, "age_years": age,
                      "dist_center_km": dist, "floor": floor, "elevator": elevator})
    return X, pd.Series(price, name="price")


def make_selection_problem(n=600, n_informative=5, n_redundant=5, n_noise=30, n_constant=2,
                           n_mostly_null=2, seed=0):
    """Problema de selección de variables con roles conocidos.

    Columnas: inf_i (informativas), red_i (copias casi idénticas de inf_i, corr ~0.98),
    noise_i (ruido puro), const_i (constantes) y null_i (80 % de nulos).
    Devuelve (X: DataFrame, y: ndarray 0/1, roles: dict rol -> lista de columnas).
    """
    if n_redundant > n_informative:
        raise ValueError("n_redundant no puede superar n_informative")
    rng = np.random.default_rng(seed)
    inf = rng.normal(size=(n, n_informative))
    w = np.linspace(1.5, 0.7, n_informative)
    logit = inf @ w + 0.5 * inf[:, 0] * inf[:, 1]
    y = (logit + rng.logistic(size=n) > 0).astype(int)
    data = {}
    for i in range(n_informative):
        data[f"inf_{i}"] = inf[:, i]
    for i in range(n_redundant):
        data[f"red_{i}"] = inf[:, i] + rng.normal(0, 0.2, n)
    for i in range(n_noise):
        data[f"noise_{i}"] = rng.normal(size=n)
    for i in range(n_constant):
        data[f"const_{i}"] = np.full(n, 3.0)
    for i in range(n_mostly_null):
        col = rng.normal(size=n)
        col[rng.random(n) < 0.8] = np.nan
        data[f"null_{i}"] = col
    X = pd.DataFrame(data)
    roles = {r: [c for c in X.columns if c.startswith(r + "_")]
             for r in ("inf", "red", "noise", "const", "null")}
    return X, y, roles
