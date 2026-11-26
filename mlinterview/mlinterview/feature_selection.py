"""Pregunta 5: tienes un conjunto de variables, ¿cómo haces una criba rápida?

La "ristra" rápida y defendible, de más barato a más informativo:
  1. Quitar variables constantes, casi constantes o con demasiados nulos.
  2. Quitar pares muy correlacionados (p. ej. > 0,95), conservando la más relacionada con el objetivo.
  3. Filtro univariante: información mutua con el objetivo.
  4. Boosting rápido + importancia por permutación en validación.
  5. Confirmar con validación cruzada que el modelo reducido no empeora.

Dos avisos que cuentan:
  * Hacer la selección DENTRO de cada fold. Si eliges variables con todos los datos y luego
    validas, las variables ya "vieron" las etiquetas de validación: el resultado sale
    optimista incluso con variables que son puro ruido (`leakage_demo`).
  * Usar el conocimiento del dominio, no solo estadística: una variable que no tendrías
    disponible en producción, o con causalidad inversa, no se queda por mucho que puntúe.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline


# --------------------------------------------------------------------------- pasos 1-2: filtros baratos
def drop_uninformative(X, min_var=1e-12, max_null_frac=0.5):
    """Quita columnas con demasiados nulos o (casi) constantes -> (X reducida, {motivo: [cols]})."""
    null_frac = X.isna().mean()
    mostly_null = list(null_frac[null_frac > max_null_frac].index)
    var = X.var(numeric_only=True, skipna=True)
    constant = [c for c in var.index if var[c] <= min_var and c not in mostly_null]
    dropped = {"nulos": mostly_null, "constantes": constant}
    return X.drop(columns=mostly_null + constant), dropped


def drop_correlated(X, y, threshold=0.95):
    """De cada grupo de columnas muy correlacionadas conserva la MÁS relacionada con `y`.

    Recorre las columnas de más a menos relevantes y descarta las que tengan correlación
    absoluta >= threshold con alguna ya conservada -> (X reducida, [descartadas]).
    """
    y = np.asarray(y, dtype=float)
    relevance = X.apply(lambda c: abs(np.corrcoef(c.to_numpy(dtype=float), y)[0, 1]))
    relevance = relevance.fillna(0.0).sort_values(ascending=False, kind="stable")
    corr = X.corr().abs()
    kept, dropped = [], []
    for col in relevance.index:
        if any(corr.loc[col, k] >= threshold for k in kept):
            dropped.append(col)
        else:
            kept.append(col)
    return X[[c for c in X.columns if c in kept]], dropped


# --------------------------------------------------------------------------- pasos 3-4: filtros informativos
def mutual_info_top(X, y, k, seed=0):
    """Las k columnas con mayor información mutua con el objetivo (captura efectos no lineales)."""
    mi = pd.Series(mutual_info_classif(X, y, random_state=seed), index=X.columns)
    return list(mi.sort_values(ascending=False, kind="stable").index[:k])


def permutation_filter(X, y, seed=0, n_repeats=8, val_size=0.3, scoring="roc_auc"):
    """Entrena un boosting y mide cuánto empeora en VALIDACIÓN al barajar cada columna.

    Conserva las que, con holgura, importan: media > 2·desviación y media > 0. La importancia
    por permutación en validación no premia el sobreajuste, a diferencia de la importancia
    interna del árbol calculada sobre los datos de entrenamiento.
    -> (columnas conservadas, Series de importancias medias).
    """
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=val_size, stratify=y, random_state=seed)
    model = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(Xtr, ytr)
    r = permutation_importance(model, Xva, yva, n_repeats=n_repeats, random_state=seed,
                               scoring=scoring)
    imp = pd.Series(r.importances_mean, index=X.columns)
    keep = [c for c, m, s in zip(X.columns, r.importances_mean, r.importances_std)
            if m > 0 and m > 2 * s]
    return keep, imp.sort_values(ascending=False)


@dataclass
class SelectionReport:
    kept: list
    dropped: dict = field(default_factory=dict)       # paso -> columnas descartadas en él
    importances: pd.Series = None


def fast_selection(X, y, k_mi=15, corr_threshold=0.95, seed=0):
    """Pasos 1-4 sobre los datos que se le pasan (que deben ser SOLO de entrenamiento)."""
    X1, dropped = drop_uninformative(X)
    X1 = X1.fillna(X1.median())
    X2, corr_dropped = drop_correlated(X1, y, corr_threshold)
    dropped["correlacionadas"] = corr_dropped
    top = mutual_info_top(X2, y, min(k_mi, X2.shape[1]), seed)
    dropped["info_mutua"] = [c for c in X2.columns if c not in top]
    keep, imp = permutation_filter(X2[top], y, seed)
    dropped["permutacion"] = [c for c in top if c not in keep]
    return SelectionReport(kept=keep, dropped=dropped, importances=imp)


# --------------------------------------------------------------------------- paso 5 y avisos: validación
def _fit_score(Xtr, ytr, Xva, yva, seed):
    m = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(Xtr, ytr)
    return float(roc_auc_score(yva, m.predict_proba(Xva)[:, 1]))


def cv_auc(X, y, n_splits=5, seed=0):
    """AUC media en validación cruzada con TODAS las columnas dadas (sin seleccionar nada)."""
    y = np.asarray(y)
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    return float(np.mean([_fit_score(X.iloc[tr], y[tr], X.iloc[va], y[va], seed)
                          for tr, va in skf.split(X, y)]))


def select_inside_cv(X, y, n_splits=5, seed=0, **selection_kwargs):
    """Selección DENTRO de cada fold: las variables se eligen solo con el train del fold.

    Devuelve {"scores": AUC por fold, "mean": media, "kept_by_fold": [...],
    "frequency": Series con la fracción de folds en que se eligió cada variable}.
    La frecuencia mide la estabilidad: una variable elegida en todos los folds es fiable;
    una elegida en uno solo es probablemente ruido.
    """
    y = np.asarray(y)
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    scores, kept_by_fold = [], []
    for tr, va in skf.split(X, y):
        rep = fast_selection(X.iloc[tr], y[tr], seed=seed, **selection_kwargs)
        if rep.kept:
            Xva = X.iloc[va][rep.kept].fillna(X.iloc[tr][rep.kept].median())
            Xtr = X.iloc[tr][rep.kept].fillna(X.iloc[tr][rep.kept].median())
            scores.append(_fit_score(Xtr, y[tr], Xva, y[va], seed))
        else:                      # nada sobrevive (p. ej. etiquetas sin señal): sin información = azar
            scores.append(0.5)
        kept_by_fold.append(rep.kept)
    freq = pd.Series([c for kept in kept_by_fold for c in kept]).value_counts() / n_splits
    return {"scores": scores, "mean": float(np.mean(scores)),
            "kept_by_fold": kept_by_fold, "frequency": freq}


def leakage_demo(n=100, p=2000, k=20, seed=0):
    """Clasificación con p >> n y etiquetas ALEATORIAS: el rendimiento real es ~50 %.

    outside: se eligen las k mejores variables con TODOS los datos y luego se valida (mal).
    inside:  la selección va dentro de un Pipeline, de modo que se rehace en cada fold (bien).
    Devuelve (exactitud_outside, exactitud_inside).
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = rng.integers(0, 2, n)
    clf = LogisticRegression(max_iter=1000)
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    Xsel = SelectKBest(f_classif, k=k).fit_transform(X, y)
    outside = cross_val_score(clf, Xsel, y, cv=cv).mean()
    inside = cross_val_score(make_pipeline(SelectKBest(f_classif, k=k), clf), X, y, cv=cv).mean()
    return float(outside), float(inside)
