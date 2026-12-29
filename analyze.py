"""Reads both result files, prints the tables, checks forest-seed noise and shuffled CV, draws the figures."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from robot import RULE_SENSORS, load, model

X, y = load()
runs = pd.DataFrame(json.load(open("results_robot.json"))["runs"])
blocks = list(KFold(n_splits=5, shuffle=False).split(X))


def seed_scores(row, seeds=range(1, 11)):
    """Test scores for one chosen sensor set, refitting the forest with 10 new seeds."""
    tr, te = blocks[row.block]
    out = []
    for s in seeds:
        m = model().set_params(random_state=s, n_jobs=-1).fit(X.iloc[tr][row.sensors], y.iloc[tr])
        out.append(balanced_accuracy_score(y.iloc[te], m.predict(X.iloc[te][row.sensors])))
    return out


scores = runs.apply(seed_scores, axis=1)
runs["test_10seeds"] = scores.map(np.mean)
runs["seed_std"] = scores.map(lambda s: np.std(s, ddof=1))
order = list(dict.fromkeys(runs.method))
print(runs.pivot(index="method", columns="block", values="test_10seeds").loc[order].round(4))
summary = runs.groupby("method").agg(
    sensors=("n_sensors", "mean"), rule_found=("rule_sensors_found", "mean"), other=("other_sensors", "mean"),
    test=("test", "mean"), worst=("test", "min"), test_10seeds=("test_10seeds", "mean"),
    seed_std=("seed_std", "mean"), subsets=("subsets_scored", "mean"),
).loc[order].round(4)
print(summary.to_string())
summary.to_csv("summary_robot.csv")

rf = model().set_params(n_jobs=-1)
for name, cv in [("shuffled", StratifiedKFold(5, shuffle=True, random_state=0)), ("time blocks", KFold(5))]:
    print(name, "CV, all 24 sensors:", round(cross_val_score(rf, X, y, cv=cv, scoring="balanced_accuracy").mean(), 4))



def heatmap(ax, values, rows, cols, top):
    """Counts as a one-colour heatmap with the number written in every cell."""
    ax.imshow(values, cmap="Blues", vmin=0, vmax=top, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, v, ha="center", va="center", fontsize=9, color="white" if v > top / 2 else "black")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_xticks(np.arange(len(cols) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)


# Figure 1: how often each method found all 4 signals in the synthetic data.
syn = pd.DataFrame(json.load(open("results_synthetic.json")))
syn["all_4"] = syn.signals_found == 4
print(syn.groupby(["total_features", "case", "method"], sort=False).agg(
    all_4=("all_4", "sum"), test=("test", "mean"), subsets=("subsets_scored", "mean"),
    seconds=("seconds", "mean")).round(3).to_string())
syn = syn[syn.method != "all features"]
methods, cases = list(dict.fromkeys(syn.method)), list(dict.fromkeys(syn.case))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, (size, part) in zip(axes, syn.groupby("total_features")):
    counts = part.pivot_table(index="method", columns="case", values="all_4", aggfunc="sum").loc[methods, cases]
    heatmap(ax, counts.to_numpy().astype(int), methods, cases, 20)
    ax.set_title(f"{size} features")
fig.suptitle("Datasets where all 4 signals were found (out of 20)")
fig.tight_layout()
fig.savefig("figures/signals_found.png", dpi=150)

# Figure 2: how often each robot sensor was picked across the 5 blocks.
show = [m for m in order if m not in ("all 24", "rule sensors")]
picked = np.array([[sum(c in s for s in runs[runs.method == m].sensors) for c in X.columns] for m in show])
fig, ax = plt.subplots(figsize=(11, 4.6))
heatmap(ax, picked, show, [c[2:] for c in X.columns], 5)
for label, c in zip(ax.get_xticklabels(), X.columns):
    if c in RULE_SENSORS:
        label.set(color="tab:red", fontweight="bold")
ax.set_xlabel("Sensor number (bold red = used by the labelling rule)")
ax.set_title("Times each sensor was picked, out of 5 test blocks")
fig.tight_layout()
fig.savefig("figures/sensors_picked.png", dpi=150)
