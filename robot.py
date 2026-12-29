"""Sensor selection when the right answer is known.

Compares feature-selection methods on the UCI wall-following robot data, whose labels
follow a fixed rule on 8 of the 24 sensors.

Usage: python robot.py            # all 5 test blocks, writes results_robot.json
       python robot.py --quick    # tiny GA, one block, checks that the code runs
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, cross_val_score

from feature_search import genetic, random_search, sequential

# OpenML codes, checked row by row against the original UCI file.
LABELS = {"1": "Move-Forward", "2": "Sharp-Right-Turn", "3": "Slight-Left-Turn", "4": "Slight-Right-Turn"}
FRONT = ["US11", "US12", "US13", "US14", "US15"]
LEFT = ["US18", "US19", "US20"]
RULE_SENSORS = FRONT + LEFT
CV = KFold(n_splits=5, shuffle=False)


def load():
    X, y = fetch_openml(data_id=1497, as_frame=True, return_X_y=True, data_home="data_cache")
    X.columns = [f"US{i}" for i in range(1, 25)]
    return X, y.astype(str).map(LABELS)


def rule(X):
    """The rule behind the labels, recovered from the data."""
    front, left = X[FRONT].min(axis=1), X[LEFT].min(axis=1)
    return np.select(
        [front <= 0.900, left <= 0.494, left <= 0.901],
        ["Sharp-Right-Turn", "Slight-Right-Turn", "Move-Forward"],
        default="Slight-Left-Turn",
    )


def model():
    return RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=0, n_jobs=1)


def cv_score(X, y, cols):
    return cross_val_score(model(), X[cols], y, cv=CV, scoring="balanced_accuracy").mean()


def run_block(block, quick=False):
    X, y = load()
    train, test = list(KFold(n_splits=5, shuffle=False).split(X))[block]
    X_tr, y_tr, X_te, y_te = X.iloc[train], y.iloc[train], X.iloc[test], y.iloc[test]
    rows = []

    def record(method, cols, evals):
        cols = [c for c in X.columns if c in cols]
        pred = model().fit(X_tr[cols], y_tr).predict(X_te[cols])
        rows.append({
            "block": block, "method": method, "n_sensors": len(cols), "sensors": cols,
            "rule_sensors_found": len(set(cols) & set(RULE_SENSORS)),
            "other_sensors": len(set(cols) - set(RULE_SENSORS)),
            "cv": round(float(cv_score(X_tr, y_tr, cols)), 4),
            "test": round(float(balanced_accuracy_score(y_te, pred)), 4),
            "subsets_scored": evals,
        })
        print(rows[-1], flush=True)

    record("all 24", list(X.columns), 0)
    record("rule sensors", RULE_SENSORS, 0)
    ranking = X.columns[np.argsort(model().fit(X_tr, y_tr).feature_importances_)[::-1]]
    args = (model(), CV, "balanced_accuracy")
    size = {"population": 6, "generations": 2} if quick else {}
    for k in (4, 8):
        record(f"importance {k}", list(ranking[:k]), 0)
        record(f"forward {k}", *sequential(X_tr, y_tr, k, *args, "forward"))
        record(f"backward {k}", *sequential(X_tr, y_tr, k, *args, "backward"))
        cols, budget = genetic(X_tr, y_tr, k, *args, seed=block, **size)
        record(f"GA max {k}", cols, budget)
        record(f"random {k}, GA budget", *random_search(X_tr, y_tr, k, *args, budget, seed=block))
    record("GA no limit", *genetic(X_tr, y_tr, None, *args, seed=block, **size))
    return rows


def main():
    X, y = load()
    out = {"rule_accuracy": float((rule(X) == y).mean()), "class_counts": y.value_counts().to_dict()}
    print(out, flush=True)
    if "--quick" in sys.argv:
        run_block(0, quick=True)
        return
    with ProcessPoolExecutor(5) as pool:
        out["runs"] = [r for rows in pool.map(run_block, range(5)) for r in rows]
    with open("results_robot.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
