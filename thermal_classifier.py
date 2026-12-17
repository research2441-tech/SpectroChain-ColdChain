"""Thermal-anomaly classification (normal / warning / critical).

Four classifiers are compared on the same shipment-level split, so readings
of one shipment never appear in both training and test data. Hyper-parameters
are chosen on a validation split that is also grouped by shipment.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import CLASS_NAMES


def softmax(z: np.ndarray) -> np.ndarray:
    """Eq. (5): P(y = c | X) = exp(z_c) / sum_j exp(z_j)."""
    z = np.atleast_2d(z)
    z = z - z.max(axis=1, keepdims=True)      # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


MODELS = {
    "Decision Tree": (lambda p: DecisionTreeClassifier(random_state=0, class_weight="balanced", **p),
                      {"max_depth": [4, 6, 8, None], "min_samples_leaf": [1, 5, 10]}),
    "SVM": (lambda p: make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced",
                                                          decision_function_shape="ovr", **p)),
            {"C": [1, 10, 100], "gamma": ["scale", 0.1]}),
    "Gradient Boosting": (lambda p: GradientBoostingClassifier(random_state=0, **p),
                          {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]}),
    "Random Forest": (lambda p: RandomForestClassifier(random_state=0, n_jobs=-1,
                                                        class_weight="balanced", **p),
                      {"n_estimators": [200, 400], "max_depth": [None, 12], "min_samples_leaf": [1, 3]}),
}


def shipment_split(groups, strata, test_fraction, val_fraction, seed):
    """Split by shipment, keeping every scenario represented in each part.

    `strata` gives the scenario of each reading; shipments are drawn per
    scenario so the test set contains normal, warning and critical cases.
    """
    rng = np.random.default_rng(seed)
    ship_stratum = pd.Series(strata, index=groups).groupby(level=0).first()
    test_s, val_s = [], []
    for _, ships in ship_stratum.groupby(ship_stratum):
        ids = rng.permutation(ships.index.to_numpy())
        n_te = max(1, int(round(test_fraction * ids.size)))
        n_va = max(1, int(round(val_fraction * ids.size)))
        test_s += ids[:n_te].tolist()
        val_s += ids[n_te:n_te + n_va].tolist()
    idx = np.arange(len(groups))
    te = idx[np.isin(groups, test_s)]
    val = idx[np.isin(groups, val_s)]
    tr = idx[~np.isin(groups, test_s + val_s)]
    return tr, val, te


def class_probabilities(model, X):
    """Probabilities for any of the four models; decision scores go through Eq. (5)."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)
        except AttributeError:
            pass
    return softmax(model.decision_function(X))


def evaluate(y_true, y_pred):
    return {
        "accuracy": 100 * accuracy_score(y_true, y_pred),
        "precision": 100 * precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": 100 * recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": 100 * f1_score(y_true, y_pred, average="macro", zero_division=0),
        "critical_recall": 100 * recall_score(y_true, y_pred, labels=[2], average="macro", zero_division=0),
    }


def compare_models(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray, strata, cfg):
    tr, val, te = shipment_split(groups, strata, cfg.data.test_fraction, cfg.data.val_fraction, cfg.data.seed)
    rows, fitted, confusions = [], {}, {}
    for name, (build, grid) in MODELS.items():
        best, best_f1 = None, -1
        for params in ParameterGrid(grid):
            m = build(params).fit(X.iloc[tr], y[tr])
            f1 = f1_score(y[val], m.predict(X.iloc[val]), average="macro")
            if f1 > best_f1:
                best, best_f1 = params, f1
        model = build(best).fit(X.iloc[np.r_[tr, val]], y[np.r_[tr, val]])
        pred = model.predict(X.iloc[te])
        res = evaluate(y[te], pred)
        res.update({"model": name, "best_params": str(best)})
        rows.append(res)
        fitted[name] = model
        confusions[name] = confusion_matrix(y[te], pred, labels=[0, 1, 2])
    table = pd.DataFrame(rows)[["model", "accuracy", "precision", "recall", "f1", "critical_recall", "best_params"]]
    split_info = {"train": len(tr), "val": len(val), "test": len(te),
                  "test_shipments": sorted(set(groups[te].tolist()))}
    return table, fitted, confusions, split_info


def confusion_frame(cm):
    names = [CLASS_NAMES[i] for i in range(3)]
    return pd.DataFrame(cm, index=[f"true_{n}" for n in names], columns=[f"pred_{n}" for n in names])
