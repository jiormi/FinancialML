"""Pregunta 5: tengo muchas variables, ¿cómo hago una criba rápida?

Frases de la respuesta que se comprueban aquí:
  "primero lo barato: constantes, nulos y variables duplicadas"
  "luego un filtro univariante (información mutua) y la importancia por permutación en validación"
  "conservo, de cada grupo correlacionado, la más relacionada con el objetivo"
  "la selección va DENTRO de la validación cruzada, o los resultados salen inflados"
  "miro la estabilidad: una variable elegida en todos los folds es fiable"
"""
import numpy as np
import pandas as pd
import pytest

from mlinterview.data import make_selection_problem
from mlinterview.feature_selection import (cv_auc, drop_correlated, drop_uninformative,
                                           fast_selection, leakage_demo, mutual_info_top,
                                           permutation_filter, select_inside_cv)


@pytest.fixture(scope="module")
def problem():
    return make_selection_problem(seed=0)


# ------------------------------------------------------------------ los datos
def test_selection_problem_has_the_declared_roles(problem):
    X, y, roles = problem
    assert {k: len(v) for k, v in roles.items()} == {"inf": 5, "red": 5, "noise": 30,
                                                      "const": 2, "null": 2}
    assert X.shape == (600, 44) and set(np.unique(y)) == {0, 1}
    assert 0.3 < y.mean() < 0.7
    for c in roles["red"]:                                          # red_i es copia casi idéntica de inf_i
        twin = c.replace("red", "inf")
        assert np.corrcoef(X[c], X[twin])[0, 1] > 0.95
    assert (X[roles["null"]].isna().mean() > 0.7).all()
    assert (X[roles["const"]].nunique() == 1).all()


def test_selection_problem_validation_and_reproducibility():
    with pytest.raises(ValueError):
        make_selection_problem(n_informative=2, n_redundant=3)
    a, ya, _ = make_selection_problem(seed=5)
    b, yb, _ = make_selection_problem(seed=5)
    assert a.equals(b) and (ya == yb).all()


# ------------------------------------------------------------------ paso 1: nulos y constantes
def test_drop_uninformative_removes_exactly_the_null_and_constant_columns(problem):
    X, _, roles = problem
    X1, dropped = drop_uninformative(X)
    assert sorted(dropped["nulos"]) == sorted(roles["null"])
    assert sorted(dropped["constantes"]) == sorted(roles["const"])
    assert X1.shape[1] == X.shape[1] - 4
    assert all(c in X1.columns for c in roles["inf"] + roles["noise"])


def test_drop_uninformative_thresholds_and_no_double_counting():
    X = pd.DataFrame({"ok": [1.0, 2, 3, 4], "const": [5.0] * 4, "half": [1.0, np.nan, np.nan, 4],
                      "all_null": [np.nan] * 4})
    _, d = drop_uninformative(X, max_null_frac=0.5)
    assert d["constantes"] == ["const"] and d["nulos"] == ["all_null"]   # una columna, un motivo
    _, d2 = drop_uninformative(X, max_null_frac=0.4)
    assert set(d2["nulos"]) == {"half", "all_null"}


# ------------------------------------------------------------------ paso 2: correlación
def test_drop_correlated_keeps_exactly_one_of_each_redundant_pair(problem):
    X, y, roles = problem
    X1, _ = drop_uninformative(X)
    X1 = X1.fillna(X1.median())
    X2, dropped = drop_correlated(X1, y, threshold=0.95)
    assert len(dropped) == 5
    for i in range(5):
        pair = {f"inf_{i}", f"red_{i}"}
        assert len(pair & set(X2.columns)) == 1                     # sobrevive una, y solo una
        assert len(pair & set(dropped)) == 1
    assert all(c in X2.columns for c in roles["noise"])             # el ruido no está correlacionado: se queda
    assert list(X2.columns) == [c for c in X1.columns if c in X2.columns]   # conserva el orden


def test_drop_correlated_keeps_the_column_more_related_to_the_target():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    y = (a + rng.normal(size=500) > 0).astype(int)
    X = pd.DataFrame({"weak": a + rng.normal(0, 0.05, 500), "strong": a})
    kept, dropped = drop_correlated(X, y, threshold=0.95)
    corr = {c: abs(np.corrcoef(X[c], y)[0, 1]) for c in X}
    assert list(kept.columns) == [max(corr, key=corr.get)] and len(dropped) == 1


def test_drop_correlated_threshold_one_keeps_everything_that_is_not_identical(problem):
    X, y, _ = problem
    X1, _ = drop_uninformative(X)
    X1 = X1.fillna(X1.median())
    kept, dropped = drop_correlated(X1, y, threshold=0.999)
    assert dropped == [] and kept.shape == X1.shape


# ------------------------------------------------------------------ pasos 3-4: filtros informativos
def test_mutual_information_ranks_informative_columns_above_noise(problem):
    X, y, roles = problem
    X1, _ = drop_uninformative(X)
    X1 = X1.fillna(X1.median())
    top = mutual_info_top(X1, y, k=8)
    assert len(top) == 8
    informative = set(roles["inf"] + roles["red"])
    assert len(informative & set(top)) >= 5                         # la mayoría de la cabeza es señal
    assert mutual_info_top(X1, y, 8) == top                         # determinista


def test_permutation_filter_keeps_signal_and_mostly_discards_noise(problem):
    X, y, roles = problem
    X1, _ = drop_uninformative(X)
    X1 = X1.fillna(X1.median())
    X2, _ = drop_correlated(X1, y)
    keep, imp = permutation_filter(X2, y)
    signal = set(roles["inf"] + roles["red"])
    assert len(set(keep) & signal) >= 3
    # el criterio 'media > 2·desviación' deja pasar algún falso positivo: es un filtro rápido, no un oráculo
    assert len(set(keep) & set(roles["noise"])) <= 6
    assert imp.is_monotonic_decreasing
    top5 = set(imp.index[:5])
    assert len(top5 & signal) >= 4                                  # las importancias más altas son señal
    assert imp.iloc[0] > 0.05 > imp[[c for c in imp.index if c in roles["noise"]]].max()   # ruido: ~0


# ------------------------------------------------------------------ la ristra completa
@pytest.fixture(scope="module")
def report(problem):
    X, y, _ = problem
    return fast_selection(X, y)


def test_fast_selection_shrinks_44_columns_to_a_handful(report, problem):
    X, _, _ = problem
    assert 3 <= len(report.kept) <= 10 < X.shape[1]
    assert set(report.dropped) == {"nulos", "constantes", "correlacionadas", "info_mutua", "permutacion"}
    assert len(report.dropped["nulos"]) == 2 and len(report.dropped["constantes"]) == 2
    assert len(report.dropped["correlacionadas"]) == 5


def test_fast_selection_keeps_real_signal_and_never_the_trivial_junk(report, problem):
    _, _, roles = problem
    signal = set(roles["inf"] + roles["red"])
    assert len(set(report.kept) & signal) >= 3
    assert not set(report.kept) & set(roles["const"] + roles["null"])
    # no se quedan las dos copias de un mismo par
    for i in range(5):
        assert len({f"inf_{i}", f"red_{i}"} & set(report.kept)) <= 1


def test_the_reduced_model_is_as_good_as_the_full_one(problem, report):
    """Paso 5: confirmar que quitar variables no cuesta rendimiento (aquí además mejora el coste de mantenerlas)."""
    X, y, roles = problem
    X_full = X.drop(columns=roles["null"] + roles["const"])
    full = cv_auc(X_full, y)
    reduced = cv_auc(X[report.kept], y)
    assert reduced > full - 0.03
    assert reduced > 0.8


def test_selected_features_beat_pure_noise(problem):
    X, y, roles = problem
    assert cv_auc(X[roles["noise"]], y) < 0.6                       # el ruido solo no predice
    assert cv_auc(X[roles["inf"]], y) > 0.8


# ------------------------------------------------------------------ selección dentro del CV y estabilidad
@pytest.fixture(scope="module")
def cv_result(problem):
    X, y, _ = problem
    return select_inside_cv(X, y)


def test_select_inside_cv_returns_one_score_and_selection_per_fold(cv_result):
    assert len(cv_result["scores"]) == 5 and len(cv_result["kept_by_fold"]) == 5
    assert cv_result["mean"] == pytest.approx(np.mean(cv_result["scores"]))
    assert cv_result["mean"] > 0.8
    assert (cv_result["frequency"] <= 1.0).all() and (cv_result["frequency"] > 0).all()


def test_stable_features_are_signal_and_unstable_ones_are_noise(cv_result, problem):
    _, _, roles = problem
    freq = cv_result["frequency"]
    stable = set(freq[freq == 1.0].index)                           # elegidas en TODOS los folds
    assert len(stable) >= 2 and stable <= set(roles["inf"] + roles["red"])
    noise_freq = freq[[c for c in freq.index if c in set(roles["noise"])]]
    assert (noise_freq < 1.0).all()                                 # el ruido nunca es estable


def test_select_inside_cv_never_sees_validation_labels(problem):
    """Si se barajan las etiquetas, la selección dentro del CV debe dar AUC ~ 0,5."""
    X, y, _ = problem
    y_shuffled = np.random.default_rng(0).permutation(y)
    res = select_inside_cv(X, y_shuffled)
    assert abs(res["mean"] - 0.5) < 0.08


# ------------------------------------------------------------------ el error clásico
def test_selecting_outside_the_cv_inflates_the_score_on_pure_noise():
    """p >> n y etiquetas aleatorias: el acierto real es 50 %, pero elegir variables con todos
    los datos antes de validar da un número 'brillante'."""
    results = [leakage_demo(seed=s) for s in range(3)]
    for outside, inside in results:
        assert outside > 0.7                                        # engañosamente alto
        assert abs(inside - 0.5) < 0.15                             # honesto: es azar
        assert outside > inside + 0.2


def test_leakage_demo_is_deterministic():
    assert leakage_demo(seed=1) == leakage_demo(seed=1)


def test_select_inside_cv_survives_a_fold_where_nothing_is_selected(monkeypatch):
    """Regresión: si ninguna variable sobrevive, el fold puntúa 0,5 en vez de romper."""
    import mlinterview.feature_selection as fs
    X, y, _ = make_selection_problem(n=200, seed=1)
    monkeypatch.setattr(fs, "permutation_filter", lambda Xs, ys, seed=0, **kw: ([], pd.Series(dtype=float)))
    res = fs.select_inside_cv(X, y, n_splits=3)
    assert res["scores"] == [0.5, 0.5, 0.5] and res["frequency"].empty
