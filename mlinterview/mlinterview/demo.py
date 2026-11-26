"""Demo en consola: `python -m mlinterview [imbalance|interpretable|selection|all]`.

Imprime los números que respaldan cada respuesta de entrevista (los mismos que verifican los tests).
"""
import argparse

import numpy as np
import pandas as pd

from .data import make_rare_event, make_selection_problem, make_valuation
from .feature_selection import cv_auc, fast_selection, leakage_demo, select_inside_cv
from .imbalance import (accuracy_of_constant, bayes_threshold, best_threshold_by_cost,
                        calibration_gap, compare_strategies, cv_average_precision, expected_cost,
                        make_model, prior_correction, stratified_split)
from .interpretable import (AdditiveSplineModel, choose_simplest_within, compare_models,
                            reason_codes)


def _title(text):
    print(f"\n=== {text} ===")


def imbalance():
    _title("Q1 · Señal al 5 %")
    X, y = make_rare_event()
    print(f"Accuracy de 'no detectar nada': {accuracy_of_constant(y):.1%}  (por eso no sirve)")
    print("\nEstrategias (test intacto, umbral 0,5):")
    print(compare_strategies(X, y).round(3).to_string())
    print("-> PR-AUC casi igual: pesos/remuestreo mueven el umbral, no mejoran el ranking,"
          " y mean_prob se aleja de la prevalencia (probabilidades descalibradas).")
    Xtr, Xte, ytr, yte = stratified_split(X, y)
    weighted = make_model("logreg", class_weight="balanced").fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    fixed = prior_correction(weighted, true_rate=y.mean())
    print(f"\nDescalibración con pesos: {calibration_gap(yte, weighted):+.3f}  -> "
          f"tras corregir el prior: {calibration_gap(yte, fixed):+.3f}")
    p = make_model("logreg").fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    cfp, cfn = 1, 20
    thr, cost = best_threshold_by_cost(yte, p, cfp, cfn)
    print(f"\nCoste (FN cuesta {cfn}x FP): umbral 0,5 -> {expected_cost(yte, p, 0.5, cfp, cfn):.0f}; "
          f"umbral Bayes {bayes_threshold(cfp, cfn):.3f} -> "
          f"{expected_cost(yte, p, bayes_threshold(cfp, cfn), cfp, cfn):.0f}; "
          f"óptimo empírico {thr:.3f} -> {cost:.0f}")
    print(f"\nFuga por sobremuestrear antes de partir (árbol, PR-AUC en CV): "
          f"dentro {cv_average_precision(X, y, True):.2f} vs fuera {cv_average_precision(X, y, False):.2f}")


def interpretable():
    _title("Q2 · Interpretabilidad para tasación")
    X, y = make_valuation()
    scores = compare_models(X, y)
    print(scores.round(3).to_string())
    pick = choose_simplest_within(scores["r2"].to_dict(),
                                  ["linear", "gam", "boosting_monotone", "boosting_free"], 0.01)
    print(f"-> Modelo más simple dentro de 0,01 de R²: {pick}")
    gam = AdditiveSplineModel().fit(X, y)
    row = X.iloc[[0]]
    c = gam.contributions(row).iloc[0]
    print(f"\nPrecio predicho: {gam.predict(row)[0]:,.0f} € = base {gam.base_:,.0f} € + "
          f"{c.sum():+,.0f} €")
    print("Motivos:", "; ".join(reason_codes(c, top=3)))


def selection():
    _title("Q5 · Criba rápida de variables")
    X, y, roles = make_selection_problem()
    rep = fast_selection(X, y)
    print(f"{X.shape[1]} columnas -> {len(rep.kept)}: {rep.kept}")
    for step, cols in rep.dropped.items():
        print(f"  descartadas por {step}: {len(cols)}")
    full = cv_auc(X.drop(columns=roles['null'] + roles['const']), y)
    cv = select_inside_cv(X, y)
    print(f"\nAUC con todas: {full:.3f} · selección dentro del CV: {cv['mean']:.3f}")
    print("Estabilidad (fracción de folds):", cv["frequency"].round(2).head(6).to_dict())
    outside, inside = leakage_demo()
    print(f"\nFuga con p>>n y etiquetas aleatorias: fuera del CV {outside:.2f} (falso) "
          f"vs dentro {inside:.2f} (≈ azar)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="mlinterview", description=__doc__)
    ap.add_argument("part", nargs="?", default="all",
                    choices=["imbalance", "interpretable", "selection", "all"])
    part = ap.parse_args(argv).part
    pd.set_option("display.width", 120)
    for name, fn in (("imbalance", imbalance), ("interpretable", interpretable),
                     ("selection", selection)):
        if part in (name, "all"):
            fn()


if __name__ == "__main__":
    main()
