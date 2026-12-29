"""When does each method find the right features? Three controlled cases, 20 datasets each.

20 or 60 features, find 4. Every case is built from 4 signals that decide the label:
  separate:    each signal is one feature and helps by itself
  overlapping: each signal is measured by 3 noisy features, the rest are noise
  paired:      signals only help in pairs (label depends on s1*s2 + s3*s4)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from feature_search import compare

CASES = ("separate", "overlapping", "paired")
N_TRAIN, N_TEST = 500, 2000
SIZES = (20, 60)


def make(case, n_features, seed):
    """Returns X, y and, for each feature, the signal it measures (-1 = noise)."""
    rng = np.random.default_rng(seed)
    n = N_TRAIN + N_TEST
    s = rng.normal(size=(n, 4))
    if case == "paired":
        target = s[:, 0] * s[:, 1] + s[:, 2] * s[:, 3]
    else:
        target = s @ np.array([1.5, 1.2, 1.0, 0.8])
    y = (target + rng.normal(scale=0.3, size=n) > 0).astype(int)
    if case == "overlapping":
        signal = np.repeat(np.arange(4), 3)
        useful = s[:, signal] + rng.normal(scale=0.3, size=(n, 12))
    else:
        signal, useful = np.arange(4), s
    noise = rng.normal(size=(n, n_features - useful.shape[1]))
    source = np.concatenate([signal, -np.ones(noise.shape[1], int)])
    order = rng.permutation(n_features)
    X = pd.DataFrame(np.hstack([useful, noise])[:, order], columns=[f"f{i}" for i in range(n_features)])
    return X, pd.Series(y), dict(zip(X.columns, source[order].tolist()))


def run(job):
    case, n_features, seed = job
    X, y, source = make(case, n_features, seed)
    rows = compare(
        X[:N_TRAIN], y[:N_TRAIN], X[N_TRAIN:], y[N_TRAIN:], 4,
        KNeighborsClassifier(15), RandomForestClassifier(200, random_state=0),
        StratifiedKFold(5, shuffle=True, random_state=0), "balanced_accuracy", seed=seed)
    for r in rows:
        found = {source[c] for c in r["features"]} - {-1}
        r.update(case=case, total_features=n_features, seed=seed, signals_found=len(found))
    return rows


def main():
    n = 1 if "--quick" in sys.argv else 20
    with ProcessPoolExecutor(6) as pool:
        rows = [r for rs in pool.map(run, [(c, f, s) for f in SIZES for c in CASES for s in range(n)]) for r in rs]
    df = pd.DataFrame(rows)
    df["all_4"] = df.signals_found == 4
    print(df.groupby(["total_features", "case", "method"], sort=False).agg(
        all_4_found=("all_4", "sum"), signals=("signals_found", "mean"), test=("test", "mean"), cv=("cv", "mean"),
        subsets=("subsets_scored", "mean"), seconds=("seconds", "mean")).round(3).to_string())
    if n > 1:
        with open("results_synthetic.json", "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
