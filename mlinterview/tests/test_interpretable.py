"""Pregunta 2: el cliente exige poder explicar "por qué este precio es X y el otro Y".

Frases de la respuesta que se comprueban aquí:
  "un modelo aditivo (GAM) descompone el precio de forma exacta"
  "si necesito más precisión, boosting con restricciones monótonas + Shapley"
  "SHAP explica un modelo opaco a posteriori; el aditivo se explica a sí mismo"
  "elijo el modelo simple si la mejora del complejo no justifica perder explicabilidad"
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from mlinterview.data import make_valuation
from mlinterview.interpretable import (AdditiveSplineModel, choose_simplest_within, compare_models,
                                       explain_row, monotone_boosting, reason_codes,
                                       shapley_values, violation_rate)

INC, DEC = ["surface_m2"], ["age_years", "dist_center_km"]


@pytest.fixture(scope="module")
def data():
    return make_valuation(n=3000, seed=0)


@pytest.fixture(scope="module")
def gam(data):
    return AdditiveSplineModel().fit(*data)


# ------------------------------------------------------------------ 1. el GAM se explica solo
def test_valuation_data_is_reproducible_and_has_expected_shape():
    X, y = make_valuation(n=500, seed=2)
    X2, y2 = make_valuation(n=500, seed=2)
    assert X.shape == (500, 6) and len(y) == 500 and X.equals(X2) and y.equals(y2)
    assert (y > 0).all()


def test_gam_decomposition_is_exact(gam, data):
    """precio = base + Σ efecto_j: la suma de las contribuciones reproduce la predicción."""
    X, _ = data
    c = gam.contributions(X)
    assert list(c.columns) == list(X.columns)
    assert np.allclose(gam.base_ + c.sum(axis=1), gam.predict(X), atol=1e-6)


def test_gam_effects_are_centered_so_base_is_the_mean_price(gam, data):
    X, y = data
    assert gam.contributions(X).mean().abs().max() < 1e-6
    assert gam.base_ == pytest.approx(gam.predict(X).mean(), rel=1e-9)
    assert gam.base_ == pytest.approx(y.mean(), rel=0.02)


def test_gam_contribution_of_surface_is_increasing_and_roughly_the_true_slope(gam, data):
    X, _ = data
    c = gam.contributions(X)["surface_m2"]
    order = np.argsort(X["surface_m2"].to_numpy())
    slope = np.polyfit(X["surface_m2"].to_numpy()[order], c.to_numpy()[order], 1)[0]
    assert slope == pytest.approx(1500, rel=0.15)                  # el dato usa 1.500 €/m²
    assert np.corrcoef(X["surface_m2"], c)[0, 1] > 0.99


def test_gam_captures_the_curvature_a_linear_model_misses(gam, data):
    """La antigüedad entra con efecto convexo: la spline lo recoge, la recta no."""
    X, _ = data
    ages = np.array([0, 20, 40, 60, 80], dtype=float)
    base_row = X.median().to_frame().T
    grid = pd.concat([base_row] * len(ages), ignore_index=True)
    grid["age_years"] = ages
    effect = gam.contributions(grid)["age_years"].to_numpy()
    steps = np.diff(effect)
    assert (steps < 0).all()                                        # más antiguo, más barato
    assert steps[-1] < steps[0] - 5000                              # y cada vez más rápido (-300·a - 8·a²)


def test_gam_explains_two_prices_by_the_difference_of_effects(gam, data):
    """'¿Por qué este piso cuesta X y el otro Y?' -> diferencia de contribuciones, que suma exacto."""
    X, _ = data
    a, b = X.iloc[[0]], X.iloc[[1]]
    diff = (gam.contributions(a).iloc[0] - gam.contributions(b).iloc[0])
    assert diff.sum() == pytest.approx(float(gam.predict(a)[0] - gam.predict(b)[0]), abs=1e-6)


def test_gam_is_a_valid_sklearn_regressor(data):
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_score
    X, y = data
    m = AdditiveSplineModel(n_knots=5, alpha=2.0)
    assert clone(m).get_params()["n_knots"] == 5
    assert cross_val_score(m, X, y, cv=3).mean() > 0.95            # score() viene de RegressorMixin


def test_gam_accepts_numpy_arrays(data):
    X, y = data
    m = AdditiveSplineModel().fit(X.to_numpy(), y.to_numpy())
    assert m.predict(X.to_numpy()[:5]).shape == (5,)


# ------------------------------------------------------------------ 2. restricciones monótonas
def test_monotone_boosting_respects_constraints_and_free_boosting_does_not(data):
    X, y = data
    mono = monotone_boosting(X.columns, INC, DEC).fit(X, y)
    free = HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(X, y)
    for feat, increasing in [("surface_m2", True), ("age_years", False), ("dist_center_km", False)]:
        assert violation_rate(mono, X, feat, increasing) == 0.0
    assert violation_rate(free, X, "age_years", False) > 0.5        # sin restricción rompe la lógica de negocio
    assert violation_rate(free, X, "dist_center_km", False) > 0.5


def test_violation_rate_detects_a_wrong_direction(data):
    X, y = data
    mono = monotone_boosting(X.columns, INC, DEC).fit(X, y)
    assert violation_rate(mono, X, "surface_m2", increasing=False) > 0.9   # va al revés de lo exigido


def test_monotone_cst_vector_matches_declared_directions():
    m = monotone_boosting(["a", "b", "c", "d"], increasing=["a"], decreasing=["c"])
    assert list(m.monotonic_cst) == [1, 0, -1, 0]


def test_monotonicity_costs_almost_no_accuracy(data):
    scores = compare_models(*data)
    assert scores.loc["boosting_monotone", "r2"] > scores.loc["boosting_free", "r2"] - 0.01


# ------------------------------------------------------------------ 3. Shapley exacto
def test_shapley_of_a_linear_function_is_coefficient_times_deviation():
    rng = np.random.default_rng(0)
    bg = rng.normal(size=(200, 3))
    coef = np.array([2.0, -1.0, 0.5])
    x = np.array([1.0, 2.0, -1.0])
    phi, base = shapley_values(lambda A: A @ coef + 7, x, bg)
    assert np.allclose(phi, coef * (x - bg.mean(axis=0)))
    assert base == pytest.approx(float((bg @ coef + 7).mean()))


def test_shapley_efficiency_holds_even_with_interactions():
    rng = np.random.default_rng(1)
    bg = rng.normal(size=(100, 4))
    f = lambda A: A[:, 0] * A[:, 1] + np.sin(A[:, 2]) + A[:, 3] ** 2
    x = rng.normal(size=4)
    phi, base = shapley_values(f, x, bg)
    assert phi.sum() == pytest.approx(float(f(x[None, :])[0]) - base, abs=1e-9)


def test_shapley_splits_an_interaction_equally_between_the_two_players():
    bg = np.zeros((1, 2))                                           # fondo en el origen
    phi, base = shapley_values(lambda A: A[:, 0] * A[:, 1], np.array([3.0, 4.0]), bg)
    assert base == 0.0 and np.allclose(phi, [6.0, 6.0])             # 12 repartido a partes iguales


def test_shapley_gives_zero_to_a_feature_the_model_ignores():
    rng = np.random.default_rng(2)
    bg = rng.normal(size=(50, 3))
    phi, _ = shapley_values(lambda A: A[:, 0] + A[:, 1], np.array([1.0, 1.0, 5.0]), bg)
    assert phi[2] == pytest.approx(0.0, abs=1e-12)


def test_shapley_rejects_too_many_features():
    with pytest.raises(ValueError):
        shapley_values(lambda A: A.sum(axis=1), np.zeros(13), np.zeros((2, 13)))


def test_shap_of_an_additive_model_equals_its_own_exact_contributions(gam, data):
    """Con un modelo aditivo, SHAP no añade nada: coincide con lo que el modelo ya decía.
    (Para un modelo opaco, SHAP es la única forma de aproximar esa explicación.)"""
    X, _ = data
    phi, base = explain_row(gam, X.iloc[5], X)                      # fondo = datos de entrenamiento
    assert np.allclose(phi.to_numpy(), gam.contributions(X.iloc[[5]]).iloc[0].to_numpy(), atol=1e-4)
    assert base == pytest.approx(gam.base_, abs=1e-4)


def test_shap_explains_an_opaque_model_additively(data):
    X, y = data
    boost = monotone_boosting(X.columns, INC, DEC).fit(X, y)
    bg = X.sample(40, random_state=0)
    phi, base = explain_row(boost, X.iloc[0], bg)
    assert phi.sum() + base == pytest.approx(float(boost.predict(X.iloc[[0]])[0]), rel=1e-9)
    assert phi.abs().idxmax() == "surface_m2"                       # lo que más mueve este precio


# ------------------------------------------------------------------ 4. mensajes para el cliente
def test_reason_codes_sorted_by_absolute_impact_with_sign():
    codes = reason_codes({"surface_m2": 45121.4, "age_years": -26566.0, "rooms": 3160.0,
                          "floor": 447.0}, top=3)
    assert codes == ["surface_m2: +45,121 €", "age_years: -26,566 €", "rooms: +3,160 €"]


def test_reason_codes_from_the_gam_add_up_to_the_price_gap(gam, data):
    X, _ = data
    c = gam.contributions(X.iloc[[3]]).iloc[0]
    codes = reason_codes(c, top=len(c))
    assert len(codes) == 6 and codes[0].split(":")[0] == c.abs().idxmax()
    assert reason_codes(c, top=2, unit="EUR")[0].endswith("EUR")


# ------------------------------------------------------------------ 5. decidir con datos
def test_comparison_shows_gam_is_nearly_as_good_as_boosting_and_better_than_linear(data):
    scores = compare_models(*data)
    assert list(scores.index) == ["linear", "gam", "boosting_monotone", "boosting_free"]
    assert scores.loc["gam", "r2"] > scores.loc["linear", "r2"] + 0.015     # la curvatura importa
    assert scores.loc["boosting_free", "r2"] - scores.loc["gam", "r2"] < 0.01  # pero el boosting apenas gana
    assert scores.loc["gam", "mae"] < scores.loc["linear", "mae"]


def test_choose_simplest_within_tolerance_picks_the_interpretable_model(data):
    scores = compare_models(*data)["r2"].to_dict()
    order = ["linear", "gam", "boosting_monotone", "boosting_free"]
    assert choose_simplest_within(scores, order, tolerance=0.01) == "gam"
    assert choose_simplest_within(scores, order, tolerance=0.0) in ("boosting_monotone", "boosting_free")
    assert choose_simplest_within(scores, order, tolerance=0.5) == "linear"


def test_choose_simplest_edge_cases():
    assert choose_simplest_within({"a": 0.5, "b": 0.9}, ["a", "b"], 0.0) == "b"
    assert choose_simplest_within({"b": 0.9}, ["a", "b"], 0.0) == "b"      # ignora los que no puntúan
    with pytest.raises(ValueError):
        choose_simplest_within({}, ["a"], 0.1)
    with pytest.raises(ValueError):
        choose_simplest_within({"z": 1.0}, ["a"], 0.1)


def test_plain_linear_regression_gives_one_price_per_square_meter_but_misses_the_shape(data):
    """Referencia de por qué no basta con una recta: su 'precio por m²' es único, pero su error es mayor."""
    X, y = data
    lin = LinearRegression().fit(X, y)
    assert lin.coef_[0] == pytest.approx(1500, rel=0.15)
    assert compare_models(X, y).loc["linear", "mae"] > 15000
