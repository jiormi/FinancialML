"""Pregunta 1: señal al 5 % y fondo al 95 %.

Cada test comprueba una frase de la respuesta:
  "la accuracy engaña", "estratifico", "los pesos y el remuestreo cambian el umbral, no el
  ranking, y descalibran las probabilidades", "ajusto el umbral con el coste del error",
  "remuestreo solo en train", "si es rarísimo, detección de anomalías".
"""
import numpy as np
import pytest

from mlinterview.data import make_rare_event
from mlinterview.imbalance import (accuracy_of_constant, average_precision, bayes_threshold, brier,
                                   best_threshold_by_cost, calibration_gap, compare_strategies,
                                   confusion_at, cv_average_precision, expected_cost, fbeta_at,
                                   isolation_forest_scores, make_model, oversample_minority,
                                   precision_recall_at, prior_correction, stratified_split,
                                   undersample_majority)


@pytest.fixture(scope="module")
def data():
    return make_rare_event(n=20000, prevalence=0.05, seed=0)


@pytest.fixture(scope="module")
def split(data):
    return stratified_split(*data)


# ------------------------------------------------------------------ los datos
def test_dataset_has_exact_prevalence_and_is_reproducible():
    X, y = make_rare_event(n=1000, prevalence=0.05, seed=3)
    assert y.sum() == 50 and X.shape == (1000, 8)
    X2, y2 = make_rare_event(n=1000, prevalence=0.05, seed=3)
    assert (y == y2).all() and X.equals(X2)
    assert not X.equals(make_rare_event(n=1000, prevalence=0.05, seed=4)[0])


def test_dataset_validation():
    for bad in (0, 0.5, 0.9, -0.1):
        with pytest.raises(ValueError):
            make_rare_event(prevalence=bad)
    with pytest.raises(ValueError):
        make_rare_event(style="otro")


# ------------------------------------------------------------------ 1. la métrica
def test_accuracy_paradox_and_pr_auc_baseline(data, split):
    X, y = data
    assert accuracy_of_constant(y) == pytest.approx(0.95)           # "no detectar nada" da 95 %
    Xtr, Xte, ytr, yte = split
    random_scores = np.random.default_rng(1).random(len(yte))
    assert average_precision(yte, random_scores) == pytest.approx(0.05, abs=0.02)   # al azar ≈ prevalencia
    model = make_model("logreg").fit(Xtr, ytr)
    ap = average_precision(yte, model.predict_proba(Xte)[:, 1])
    assert ap > 5 * 0.05                                            # un modelo real supera 5 veces el azar


def test_confusion_precision_recall_and_fbeta_on_a_tiny_example():
    y = [1, 0, 1, 1, 0, 0]
    s = [0.9, 0.8, 0.7, 0.4, 0.3, 0.1]
    assert confusion_at(y, s, 0.5) == (2, 1, 1, 2)                  # tp, fp, fn, tn
    p, r = precision_recall_at(y, s, 0.5)
    assert (p, r) == (pytest.approx(2 / 3), pytest.approx(2 / 3))
    p, r = precision_recall_at(y, s, 0.35)                           # 4 positivos predichos: 3 aciertos
    assert (p, r) == (pytest.approx(0.75), pytest.approx(1.0))
    assert fbeta_at(y, s, 0.35, beta=2) == pytest.approx(5 * 0.75 / (4 * 0.75 + 1))
    assert fbeta_at(y, s, 0.35, beta=2) > fbeta_at(y, s, 0.35, beta=1)   # beta>1 premia el recall alto
    assert precision_recall_at(y, s, 2.0) == (0.0, 0.0)             # sin predicciones positivas
    assert fbeta_at(y, s, 2.0) == 0.0


# ------------------------------------------------------------------ 2. estratificar
def test_stratified_split_keeps_the_rare_class_proportion(split):
    Xtr, Xte, ytr, yte = split
    assert ytr.mean() == pytest.approx(0.05, abs=0.001)
    assert yte.mean() == pytest.approx(0.05, abs=0.001)
    assert len(Xtr) + len(Xte) == 20000


# ------------------------------------------------------------------ 3. remuestreo (solo en train)
def test_undersampling_keeps_all_positives_and_drops_only_negatives(split):
    Xtr, _, ytr, _ = split
    Xu, yu = undersample_majority(Xtr, ytr, ratio=1.0, seed=0)
    assert yu.sum() == ytr.sum() and (yu == 0).sum() == ytr.sum()    # clases equilibradas
    assert len(Xu) == len(yu) and set(Xu.index) <= set(Xtr.index)    # no inventa filas
    Xu2, yu2 = undersample_majority(Xtr, ytr, ratio=3.0, seed=0)
    assert (yu2 == 0).sum() == 3 * yu2.sum()
    assert (undersample_majority(Xtr, ytr, seed=0)[1] == yu).all()    # reproducible


def test_oversampling_duplicates_positives_without_touching_negatives(split):
    Xtr, _, ytr, _ = split
    Xo, yo = oversample_minority(Xtr, ytr, ratio=1.0, seed=0)
    assert (yo == 1).sum() == (yo == 0).sum() == (ytr == 0).sum()
    assert Xo.duplicated().sum() > 0                                  # hay filas repetidas
    assert len(Xo) > len(Xtr) and (ytr == 1).sum() < (yo == 1).sum()
    arr, lab = oversample_minority(Xtr.to_numpy(), ytr)               # también acepta arrays
    assert arr.shape[0] == len(lab)


def test_resampling_before_splitting_inflates_the_score_through_leakage(data):
    """El error clásico: sobremuestrear ANTES de partir. Las copias de un positivo caen a la
    vez en train y en validación, y un modelo que memoriza 'acierta' sin ser mejor."""
    X, y = data
    honest = cv_average_precision(X, y, resample_inside=True, model="tree")
    leaked = cv_average_precision(X, y, resample_inside=False, model="tree")
    assert leaked > honest + 0.5
    assert honest < 0.3                                               # sin fuga el árbol memorizador no es bueno


# ------------------------------------------------------------------ pesos y remuestreo: umbral, no ranking
@pytest.fixture(scope="module")
def strategies(data):
    return compare_strategies(*data, model="logreg", seed=0)


def test_weights_and_resampling_do_not_improve_the_ranking(strategies):
    ap = strategies["ap"]
    assert (ap - ap["baseline"]).abs().max() < 0.05                   # la PR-AUC apenas cambia


def test_weights_and_resampling_move_the_operating_point(strategies):
    base = strategies.loc["baseline"]
    for name in ("class_weight", "undersample", "oversample"):
        row = strategies.loc[name]
        assert row["recall"] > base["recall"] + 0.4                   # detectan muchos más positivos...
        assert row["precision"] < base["precision"] - 0.3             # ...a costa de muchos falsos positivos


def test_weights_and_resampling_distort_the_probabilities(strategies, data):
    prevalence = data[1].mean()
    assert strategies.loc["baseline", "mean_prob"] == pytest.approx(prevalence, abs=0.01)
    for name in ("class_weight", "undersample", "oversample"):
        assert strategies.loc[name, "mean_prob"] > 3 * prevalence     # sobrestiman la probabilidad
        assert strategies.loc[name, "brier"] > strategies.loc["baseline", "brier"]


# ------------------------------------------------------------------ 4. umbral por coste y calibración
@pytest.fixture(scope="module")
def baseline_probs(split):
    Xtr, Xte, ytr, yte = split
    return make_model("logreg").fit(Xtr, ytr).predict_proba(Xte)[:, 1], yte


def test_bayes_threshold_formula():
    assert bayes_threshold(1, 20) == pytest.approx(1 / 21)
    assert bayes_threshold(1, 1) == 0.5
    assert bayes_threshold(10, 1) > 0.5                               # si el falso positivo es lo caro, umbral alto


def test_cost_aware_threshold_beats_the_default_half(baseline_probs):
    p, y = baseline_probs
    cfp, cfn = 1, 20
    at_half = expected_cost(y, p, 0.5, cfp, cfn)
    at_bayes = expected_cost(y, p, bayes_threshold(cfp, cfn), cfp, cfn)
    assert at_bayes < 0.6 * at_half                                   # recorta el coste más de un 40 %
    thr, cost = best_threshold_by_cost(y, p, cfp, cfn)
    assert cost <= at_bayes
    assert thr == pytest.approx(bayes_threshold(cfp, cfn), abs=0.03)  # el empírico cae cerca del teórico


def test_best_threshold_matches_brute_force_including_ties():
    rng = np.random.default_rng(0)
    s = np.round(rng.random(200), 1)                                  # muchos empates
    y = (rng.random(200) < 0.2 + 0.5 * s).astype(int)
    thr, cost = best_threshold_by_cost(y, s, cost_fp=2, cost_fn=5)
    brute = min(expected_cost(y, s, t, 2, 5) for t in np.unique(s))
    assert cost == pytest.approx(min(brute, 5 * y.sum()))
    assert expected_cost(y, s, thr, 2, 5) == pytest.approx(cost)


def test_best_threshold_can_decide_to_flag_nothing():
    thr, cost = best_threshold_by_cost([0, 0, 1], [0.9, 0.8, 0.1], cost_fp=100, cost_fn=1)
    assert thr > 0.9 and cost == 1.0                                  # perder el positivo sale más barato


def test_prior_correction_restores_calibration_after_class_weights(split, data):
    Xtr, Xte, ytr, yte = split
    prevalence = data[1].mean()
    weighted = make_model("logreg", class_weight="balanced").fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    fixed = prior_correction(weighted, true_rate=prevalence)          # el modelo 'veía' 50 / 50
    assert calibration_gap(yte, weighted) > 0.15                      # muy sobrestimado
    assert abs(calibration_gap(yte, fixed)) < 0.01                    # corregido
    assert brier(yte, fixed) < 0.5 * brier(yte, weighted)
    assert average_precision(yte, fixed) == pytest.approx(average_precision(yte, weighted))  # transformación monótona


def test_corrected_probabilities_make_the_default_threshold_sensible_again(split, data):
    Xtr, Xte, ytr, yte = split
    weighted = make_model("logreg", class_weight="balanced").fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    fixed = prior_correction(weighted, true_rate=data[1].mean())
    # con costes iguales el umbral óptimo es 0,5, pero solo sobre probabilidades calibradas
    assert expected_cost(yte, fixed, 0.5, 1, 1) < 0.5 * expected_cost(yte, weighted, 0.5, 1, 1)


def test_prior_correction_edge_cases():
    p = np.array([0.0, 0.3, 1.0])
    out = prior_correction(p, true_rate=0.05)
    assert np.isfinite(out).all() and (out >= 0).all() and (out <= 1).all()
    assert prior_correction(p, true_rate=0.5, train_rate=0.5)[1] == pytest.approx(0.3)   # sin cambio de prior
    assert (np.diff(prior_correction(np.linspace(0.01, 0.99, 20), 0.05)) > 0).all()      # monótona


# ------------------------------------------------------------------ 5. anomalías
def test_isolation_forest_finds_heavy_tailed_events_a_linear_model_cannot():
    X, y = make_rare_event(n=10000, prevalence=0.02, style="outlier", seed=0)
    ap_forest = average_precision(y, isolation_forest_scores(X))      # sin etiquetas
    Xtr, Xte, ytr, yte = stratified_split(X, y)
    linear = make_model("logreg").fit(Xtr, ytr)
    ap_linear = average_precision(yte, linear.predict_proba(Xte)[:, 1])
    assert ap_forest > 10 * 0.02                                      # >10 veces el azar sin ver etiquetas
    assert ap_forest > ap_linear + 0.1


def test_make_model_rejects_unknown_kind():
    with pytest.raises(ValueError):
        make_model("svm")
