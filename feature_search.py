"""Compare feature-selection methods on the same data, split and score.

    python feature_search.py mydata.csv --target label --max-features 5

Expects numeric feature columns. Add --regression for a numeric target and
--time-order if the rows are a recording over time.
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import get_scorer
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn_genetic import GAFeatureSelectionCV


def importance(X, y, k, forest):
    """Top k features by random-forest importance."""
    scores = forest.fit(X, y).feature_importances_
    return list(X.columns[np.argsort(scores)[::-1][:k]]), 0


def sequential(X, y, k, estimator, cv, scoring, direction):
    """Greedy search: add (forward) or drop (backward) one feature at a time."""
    sfs = SequentialFeatureSelector(
        estimator, n_features_to_select=k, direction=direction, scoring=scoring, cv=cv
    ).fit(X, y)
    n = X.shape[1]
    steps = k if direction == "forward" else n - k
    return list(X.columns[sfs.get_support()]), sum(n - i for i in range(steps))


def genetic(X, y, k, estimator, cv, scoring, seed=0, population=30, generations=25):
    """GAFeatureSelectionCV with at most k features (k=None means no limit)."""
    ga = GAFeatureSelectionCV(
        estimator, cv=cv, scoring=scoring, max_features=k, population_size=population,
        generations=generations, n_jobs=1, random_state=seed, verbose=False,
    ).fit(X, y)
    # cross_validate_calls is a running total, so the last value is the full count.
    return list(X.columns[ga.support_]), int(ga.history["cross_validate_calls"][-1])


def random_search(X, y, k, estimator, cv, scoring, budget, seed=0):
    """Best of `budget` random subsets with k features."""
    rng = np.random.default_rng(seed)
    best_score, best = -np.inf, None
    for _ in range(budget):
        cols = X.columns[np.sort(rng.choice(X.shape[1], k, replace=False))]
        score = cross_val_score(estimator, X[cols], y, cv=cv, scoring=scoring).mean()
        if score > best_score:
            best_score, best = score, list(cols)
    return best, budget


def compare(X_tr, y_tr, X_te, y_te, k, estimator, forest, cv, scoring, seed=0):
    """Run every method on the training data only. Returns one row per method."""
    rows = []

    def record(method, search):
        start = time.time()
        cols, evals = search()
        seconds = time.time() - start
        cols = [c for c in X_tr.columns if c in cols]
        fitted = estimator.fit(X_tr[cols], y_tr)
        rows.append({
            "method": method, "features": cols, "n_features": len(cols), "subsets_scored": evals,
            "cv": float(cross_val_score(estimator, X_tr[cols], y_tr, cv=cv, scoring=scoring).mean()),
            "test": float(get_scorer(scoring)(fitted, X_te[cols], y_te)), "seconds": seconds,
        })
        return evals

    args = (X_tr, y_tr, k, estimator, cv, scoring)
    record("all features", lambda: (list(X_tr.columns), 0))
    record("importance", lambda: importance(X_tr, y_tr, k, forest))
    record("forward", lambda: sequential(*args, "forward"))
    record("backward", lambda: sequential(*args, "backward"))
    budget = record("GA", lambda: genetic(*args, seed=seed))
    record("random, GA budget", lambda: random_search(*args, budget, seed=seed))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("--target", required=True)
    p.add_argument("--max-features", type=int, required=True)
    p.add_argument("--regression", action="store_true")
    p.add_argument("--time-order", action="store_true", help="split in contiguous blocks, never shuffle")
    p.add_argument("--folds", type=int, default=3, help="number of outer test folds")
    p.add_argument("--trees", type=int, default=50)
    a = p.parse_args()

    data = pd.read_csv(a.csv)
    if a.target not in data:
        p.error(f"no column named {a.target!r}")
    X, y = data.drop(columns=a.target), data[a.target]
    bad = list(X.columns[[not pd.api.types.is_numeric_dtype(t) for t in X.dtypes]])
    if bad:
        p.error(f"these columns are not numeric: {bad}")
    if not 1 <= a.max_features < X.shape[1]:
        p.error(f"--max-features must be between 1 and {X.shape[1] - 1}")

    Forest = RandomForestRegressor if a.regression else RandomForestClassifier
    forest = Forest(n_estimators=a.trees, random_state=0, n_jobs=-1)
    scoring = "r2" if a.regression else "balanced_accuracy"

    def splitter(n):
        if a.time_order:
            return KFold(n)
        return (KFold if a.regression else StratifiedKFold)(n, shuffle=True, random_state=0)

    rows = []
    for fold, (tr, te) in enumerate(splitter(a.folds).split(X, y)):
        print(f"outer fold {fold + 1} of {a.folds} ...", flush=True)
        for row in compare(X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te], a.max_features,
                           forest, forest, splitter(3), scoring, seed=fold):
            rows.append({"fold": fold, **row})
            print(f"  {row['method']:18s} test {row['test']:.3f}  {', '.join(row['features'][:8])}"
                  + (" ..." if row["n_features"] > 8 else ""), flush=True)
    table = pd.DataFrame(rows).groupby("method", sort=False).agg(
        test_mean=("test", "mean"), test_worst=("test", "min"),
        subsets_scored=("subsets_scored", "mean"), seconds=("seconds", "mean"))
    print(f"\nAverage over {a.folds} outer folds ({scoring}):\n{table.round(3).to_string()}")


if __name__ == "__main__":
    main()
