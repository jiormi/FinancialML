"""Pregunta 1: si la señal es el 5 % de la muestra y el resto fondo, ¿qué haces?

Respuesta en el orden en que se defiende:
  1. La métrica primero. La accuracy engaña (predecir siempre "fondo" da 95 %): usa
     PR-AUC (average precision), precisión/recall en un umbral, F-beta o el coste de negocio.
  2. Partición y validación cruzada ESTRATIFICADAS.
  3. Compensar el desbalance con pesos de clase antes que remuestrear. Si remuestreas,
     SOLO en entrenamiento: remuestrear antes de partir filtra duplicados a validación.
  4. Ajustar el umbral de decisión con el coste de cada error, y calibrar las
     probabilidades si has usado pesos o remuestreo (los distorsionan).
  5. Si la señal es extremadamente rara, considerar detección de anomalías.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


# --------------------------------------------------------------------------- 1. métricas
def accuracy_of_constant(y, label=0):
    """Accuracy de un 'modelo' que responde siempre `label`: la paradoja de la accuracy."""
    return float(np.mean(np.asarray(y) == label))


def average_precision(y, scores):
    """PR-AUC (average precision). Un clasificador al azar obtiene ~ la prevalencia, no 0,5."""
    return float(average_precision_score(y, scores))


def confusion_at(y, scores, threshold):
    """(tp, fp, fn, tn) prediciendo positivo cuando score >= threshold."""
    y = np.asarray(y).astype(bool)
    pred = np.asarray(scores) >= threshold
    return (int((pred & y).sum()), int((pred & ~y).sum()),
            int((~pred & y).sum()), int((~pred & ~y).sum()))


def precision_recall_at(y, scores, threshold):
    tp, fp, fn, _ = confusion_at(y, scores, threshold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def fbeta_at(y, scores, threshold, beta=2.0):
    """F-beta: beta > 1 pesa más el recall (útil cuando perder un positivo cuesta más)."""
    p, r = precision_recall_at(y, scores, threshold)
    if p == 0 and r == 0:
        return 0.0
    return (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


# --------------------------------------------------------------------------- 2. partición
def stratified_split(X, y, test_size=0.3, seed=0):
    """Partición que conserva la proporción de positivos en train y test."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


# --------------------------------------------------------------------------- 3. remuestreo
def _take(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]


def undersample_majority(X, y, ratio=1.0, seed=0):
    """Conserva todos los positivos y `ratio` negativos por positivo (al azar).
    Solo para el conjunto de ENTRENAMIENTO."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    keep_neg = rng.choice(neg, size=min(len(neg), int(round(ratio * len(pos)))), replace=False)
    idx = np.sort(np.concatenate([pos, keep_neg]))
    return _take(X, idx), y[idx]


def oversample_minority(X, y, ratio=1.0, seed=0):
    """Duplica positivos (con reemplazo) hasta que haya `ratio` positivos por negativo.
    Solo para el conjunto de ENTRENAMIENTO."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_target = int(round(ratio * len(neg)))
    extra = rng.choice(pos, size=max(0, n_target - len(pos)), replace=True)
    idx = np.concatenate([np.arange(len(y)), extra])
    return _take(X, idx), y[idx]


def make_model(kind="logreg", class_weight=None, seed=0):
    if kind == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=1000, class_weight=class_weight))
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=150, class_weight=class_weight,
                                              random_state=seed)
    if kind == "tree":           # modelo que memoriza: ideal para ver fugas de datos
        return DecisionTreeClassifier(random_state=seed)
    raise ValueError(f"modelo desconocido: {kind!r}")


def compare_strategies(X, y, model="logreg", seed=0):
    """Compara baseline / pesos de clase / submuestreo / sobremuestreo en un test intacto.

    El remuestreo se aplica solo al train; el test conserva la prevalencia real.
    Columnas: ap (PR-AUC), recall y precision con umbral 0,5, mean_prob (probabilidad media
    predicha: debería parecerse a la prevalencia si el modelo está calibrado) y brier.
    """
    Xtr, Xte, ytr, yte = stratified_split(X, y, seed=seed)
    strategies = {
        "baseline": (Xtr, ytr, None),
        "class_weight": (Xtr, ytr, "balanced"),
        "undersample": (*undersample_majority(Xtr, ytr, seed=seed), None),
        "oversample": (*oversample_minority(Xtr, ytr, seed=seed), None),
    }
    rows = []
    for name, (Xs, ys, cw) in strategies.items():
        m = make_model(model, class_weight=cw, seed=seed).fit(Xs, ys)
        p = m.predict_proba(Xte)[:, 1]
        prec, rec = precision_recall_at(yte, p, 0.5)
        rows.append({"strategy": name, "ap": average_precision(yte, p), "recall": rec,
                     "precision": prec, "mean_prob": float(p.mean()), "brier": brier(yte, p)})
    return pd.DataFrame(rows).set_index("strategy")


def cv_average_precision(X, y, resample_inside=True, model="tree", n_splits=5, seed=0):
    """PR-AUC media en validación cruzada estratificada con sobremuestreo.

    resample_inside=True  (correcto): se sobremuestrea solo el train de cada fold.
    resample_inside=False (el error clásico): se sobremuestrea ANTES de partir, así las
    copias de un positivo caen a la vez en train y en validación y el modelo "acierta"
    porque memorizó. La puntuación sale inflada sin que el modelo sea mejor.
    """
    y = np.asarray(y)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []
    if resample_inside:
        for tr, va in skf.split(X, y):
            Xt, yt = oversample_minority(_take(X, tr), y[tr], seed=seed)
            m = make_model(model, seed=seed).fit(Xt, yt)
            scores.append(average_precision(y[va], m.predict_proba(_take(X, va))[:, 1]))
    else:
        Xo, yo = oversample_minority(X, y, seed=seed)
        for tr, va in skf.split(Xo, yo):
            m = make_model(model, seed=seed).fit(_take(Xo, tr), yo[tr])
            scores.append(average_precision(yo[va], m.predict_proba(_take(Xo, va))[:, 1]))
    return float(np.mean(scores))


# --------------------------------------------------------------------------- 4. umbral y calibración
def expected_cost(y, scores, threshold, cost_fp, cost_fn):
    """Coste total = falsos positivos · cost_fp + falsos negativos · cost_fn."""
    _, fp, fn, _ = confusion_at(y, scores, threshold)
    return fp * cost_fp + fn * cost_fn


def bayes_threshold(cost_fp, cost_fn):
    """Umbral óptimo de probabilidad si las probabilidades están CALIBRADAS: cfp / (cfp + cfn).
    Con un falso negativo 20 veces más caro que un falso positivo, basta con p >= 1/21."""
    return cost_fp / (cost_fp + cost_fn)


def best_threshold_by_cost(y, scores, cost_fp, cost_fn):
    """Umbral empírico que minimiza el coste -> (umbral, coste). Predice positivo si score >= umbral."""
    y = np.asarray(y).astype(int)
    s = np.asarray(scores, dtype=float)
    order = np.argsort(-s, kind="stable")
    s, yy = s[order], y[order]
    tp, fp = np.cumsum(yy), np.cumsum(1 - yy)
    last = np.flatnonzero(np.r_[s[1:] != s[:-1], True])          # fin de cada grupo de scores iguales
    cost = fp[last] * cost_fp + (yy.sum() - tp[last]) * cost_fn
    j = int(np.argmin(cost))
    none_cost = yy.sum() * cost_fn                                # no marcar nada
    if none_cost < cost[j]:
        return float(s[0]) + 1.0, float(none_cost)
    return float(s[last[j]]), float(cost[j])


def prior_correction(p, true_rate, train_rate=0.5):
    """Corrige probabilidades de un modelo entrenado con otra prevalencia efectiva.

    Con class_weight='balanced' el modelo "ve" los dos grupos al 50 % (train_rate=0.5) y
    sobrestima la probabilidad de positivo. La corrección reescala los odds:
        odds_real = odds_modelo · [true_rate/(1-true_rate)] / [train_rate/(1-train_rate)]
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    odds = p / (1 - p) * (true_rate / (1 - true_rate)) / (train_rate / (1 - train_rate))
    return odds / (1 + odds)


def brier(y, p):
    """Error cuadrático medio de las probabilidades (menor = mejor calibradas y más nítidas)."""
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y)) ** 2))


def calibration_gap(y, p):
    """Probabilidad media predicha menos prevalencia real (≈ 0 si está calibrado 'en grande')."""
    return float(np.mean(p) - np.mean(y))


# --------------------------------------------------------------------------- 5. anomalías
def isolation_forest_scores(X, seed=0, n_estimators=200):
    """Puntuación de anomalía SIN usar etiquetas (mayor = más raro)."""
    forest = IsolationForest(n_estimators=n_estimators, random_state=seed).fit(X)
    return -forest.score_samples(X)
