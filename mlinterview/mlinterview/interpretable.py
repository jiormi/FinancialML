"""Pregunta 2: el cliente exige interpretabilidad ("por qué este precio es X y el otro Y").

Respuesta en el orden en que se defiende:
  1. Empezar por un modelo interpretable POR DISEÑO: lineal/GLM, GAM o EBM, árboles poco
     profundos. Descomponen el precio de forma exacta:
         precio = base + efecto(superficie) + efecto(ubicación) + efecto(antigüedad) + ...
  2. Si hace falta más precisión: gradient boosting con RESTRICCIONES MONÓTONAS (más metros
     nunca baja el precio) y SHAP para explicar cada predicción.
  3. Matiz: SHAP es una explicación a posteriori de un modelo opaco; un modelo aditivo explica
     el precio EXACTAMENTE. Con variables correlacionadas, SHAP puede inducir a error.
  4. Decidir con datos: compara un modelo simple de referencia con el complejo y quédate con
     el simple si la mejora no justifica perder explicabilidad.
"""
import math

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


# --------------------------------------------------------------------------- 1. modelo aditivo (GAM)
class AdditiveSplineModel(RegressorMixin, BaseEstimator):
    """GAM mínimo: intercepto + Σ f_j(x_j), con cada f_j una spline y ajuste Ridge conjunto.

    Interpretable por diseño: `contributions(X)` devuelve cuánto aporta cada variable a cada
    precio, y la suma (más la base) reproduce `predict` exactamente. Cada efecto está
    centrado (media 0 en entrenamiento), de modo que `base_` es el precio medio.
    """

    def __init__(self, n_knots=6, degree=3, alpha=1.0):
        self.n_knots = n_knots
        self.degree = degree
        self.alpha = alpha

    def _basis(self, X):
        return [t.transform(X[[c]]) for c, t in zip(self.columns_, self.splines_)]

    def fit(self, X, y):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.splines_ = []
        for c in self.columns_:
            few = X[c].nunique() <= 10                      # binarias/discretas: nudos uniformes
            self.splines_.append(SplineTransformer(
                n_knots=self.n_knots, degree=self.degree, include_bias=False,
                knots="uniform" if few else "quantile", extrapolation="constant").fit(X[[c]]))
        blocks = self._basis(X)
        self.slices_, start = [], 0
        for b in blocks:
            self.slices_.append(slice(start, start + b.shape[1]))
            start += b.shape[1]
        self.ridge_ = Ridge(alpha=self.alpha).fit(np.hstack(blocks), np.asarray(y, dtype=float))
        raw = [b @ self.ridge_.coef_[s] for b, s in zip(blocks, self.slices_)]
        self.means_ = np.array([r.mean() for r in raw])
        self.base_ = float(self.ridge_.intercept_ + self.means_.sum())
        return self

    def predict(self, X):
        X = pd.DataFrame(X)[self.columns_]
        return self.ridge_.predict(np.hstack(self._basis(X)))

    def contributions(self, X):
        """DataFrame (una columna por variable): efecto de cada variable sobre cada fila.
        Se cumple: base_ + contributions(X).sum(axis=1) == predict(X)."""
        X = pd.DataFrame(X)[self.columns_]
        cols = {c: b @ self.ridge_.coef_[s] - m
                for c, b, s, m in zip(self.columns_, self._basis(X), self.slices_, self.means_)}
        return pd.DataFrame(cols, index=X.index)


# --------------------------------------------------------------------------- 2. boosting monótono
def monotone_boosting(columns, increasing=(), decreasing=(), seed=0, max_iter=200):
    """HistGradientBoostingRegressor con restricciones monótonas (sin entrenar).

    increasing: variables cuyo aumento nunca puede bajar la predicción (p. ej. superficie).
    decreasing: variables cuyo aumento nunca puede subirla (p. ej. antigüedad, distancia).
    """
    cst = [1 if c in increasing else -1 if c in decreasing else 0 for c in columns]
    return HistGradientBoostingRegressor(monotonic_cst=cst, max_iter=max_iter, random_state=seed)


def violation_rate(model, X, feature, increasing=True, n_rows=150, n_grid=25, seed=0):
    """Fracción de filas para las que la predicción NO es monótona en `feature` al barrerla
    de su percentil 1 al 99 con las demás variables fijas. 0.0 = respeta la restricción."""
    X = pd.DataFrame(X).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    rows = X.iloc[rng.choice(len(X), size=min(n_rows, len(X)), replace=False)].reset_index(drop=True)
    grid = np.linspace(X[feature].quantile(0.01), X[feature].quantile(0.99), n_grid)
    sweep = rows.loc[rows.index.repeat(n_grid)].reset_index(drop=True)
    sweep[feature] = np.tile(grid, len(rows))
    pred = model.predict(sweep).reshape(len(rows), n_grid)
    step = np.diff(pred, axis=1)
    tol = 1e-9 * max(1.0, float(np.abs(pred).max()))
    bad = (step < -tol) if increasing else (step > tol)
    return float(bad.any(axis=1).mean())


# --------------------------------------------------------------------------- 3. Shapley exacto
def shapley_values(predict, x, background):
    """Valores de Shapley exactos (esperanza marginal sobre `background`) de UNA fila.

    v(S) = media de predict con las variables de S fijadas a x y el resto tomadas del fondo.
    Coste 2^d evaluaciones: es la definición, útil para entender SHAP con pocas variables
    (d <= 12). Devuelve (phi, base) con base = predicción media del fondo y
    phi.sum() == predict(x) - base (propiedad de eficiencia).
    """
    x = np.asarray(x, dtype=float)
    bg = np.asarray(background, dtype=float)
    d = len(x)
    if d > 12:
        raise ValueError("demasiadas variables para el cálculo exacto (máximo 12)")
    v = np.empty(1 << d)
    for mask in range(1 << d):
        z = bg.copy()
        for j in range(d):
            if mask >> j & 1:
                z[:, j] = x[j]
        v[mask] = float(np.mean(predict(z)))
    fact = [math.factorial(i) for i in range(d + 1)]
    phi = np.zeros(d)
    for j in range(d):
        bit = 1 << j
        for mask in range(1 << d):
            if mask & bit:
                continue
            s = bin(mask).count("1")
            phi[j] += fact[s] * fact[d - s - 1] / fact[d] * (v[mask | bit] - v[mask])
    return phi, float(v[0])


def explain_row(model, row, background):
    """Shapley exacto de un modelo sklearn para una fila (Series) -> (Series phi, base)."""
    cols = list(background.columns)
    phi, base = shapley_values(lambda A: model.predict(pd.DataFrame(A, columns=cols)),
                               row[cols].to_numpy(dtype=float), background.to_numpy(dtype=float))
    return pd.Series(phi, index=cols), base


def reason_codes(contrib, top=3, unit="€"):
    """Frases para el cliente con los `top` factores que más mueven el precio, de mayor a
    menor impacto absoluto: 'surface_m2: +45,000 €'."""
    c = pd.Series(contrib)
    order = c.abs().sort_values(ascending=False).index[:top]
    return [f"{k}: {c[k]:+,.0f} {unit}" for k in order]


# --------------------------------------------------------------------------- 4. decidir con datos
def compare_models(X, y, n_splits=5, seed=0):
    """R² y MAE en validación cruzada de: lineal, GAM, boosting monótono y boosting libre."""
    X = pd.DataFrame(X)
    y = np.asarray(y, dtype=float)
    models = {
        "linear": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "gam": lambda: AdditiveSplineModel(),
        "boosting_monotone": lambda: monotone_boosting(
            X.columns, increasing=["surface_m2"], decreasing=["age_years", "dist_center_km"],
            seed=seed),
        "boosting_free": lambda: HistGradientBoostingRegressor(max_iter=200, random_state=seed),
    }
    rows = []
    for name, make in models.items():
        r2, mae = [], []
        for tr, va in KFold(n_splits, shuffle=True, random_state=seed).split(X):
            m = make().fit(X.iloc[tr], y[tr])
            pred = m.predict(X.iloc[va])
            r2.append(r2_score(y[va], pred))
            mae.append(mean_absolute_error(y[va], pred))
        rows.append({"model": name, "r2": float(np.mean(r2)), "mae": float(np.mean(mae))})
    return pd.DataFrame(rows).set_index("model")


def choose_simplest_within(scores, order, tolerance):
    """Regla de decisión: el modelo MÁS SIMPLE cuya puntuación (mayor = mejor) queda a menos
    de `tolerance` de la mejor. `order` va de más simple a más complejo."""
    if not scores:
        raise ValueError("scores vacío")
    best = max(scores.values())
    for name in order:
        if name in scores and scores[name] >= best - tolerance:
            return name
    raise ValueError("ningún modelo de `order` está en `scores`")
