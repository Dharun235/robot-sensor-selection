# GA or greedy? Choosing a feature-selection method

[sklearn-genetic-opt](https://github.com/rodrigo-arenas/Sklearn-genetic-opt) can select features
with a genetic algorithm (GA), through `GAFeatureSelectionCV`. When is that worth the extra
compute over simpler methods?

This repo tests it on data where the right features are known, and includes a script that runs the
same comparison on your own CSV.

**Short answer from these tests:**

- **Features help on their own:** forward greedy selection found the right ones every time, and was
  the cheapest search.
- **Features only help in combination:** forward greedy almost always failed. The GA did much
  better, but **backward greedy selection was the most reliable**.
- **The GA did not beat backward selection overall.** At 60 features it was about 3 times faster,
  but it missed signals more often.

Tested with sklearn-genetic-opt 0.18.0, scikit-learn 1.10.0 and Python 3.12.

## The methods

| Method | How it works |
|---|---|
| Importance | Keep the top features by random-forest importance |
| Forward greedy | Start empty, add the best next feature |
| Backward greedy | Start with everything, drop the least useful feature |
| GA | `GAFeatureSelectionCV`, 30 subsets evolved over 25 generations |
| Random search | Score as many random subsets as the GA did, keep the best |

Random search is there as a check: if the GA cannot beat it, the evolution adds nothing.

Every method selects using the training data only. Forward, backward, the GA and random search all
use the same model, the same cross-validation splits and the same score.

## Try it on your data

```bash
git clone https://github.com/Dharun235/ga-or-greedy && cd ga-or-greedy
uv venv --python 3.12 && uv pip install -r requirements.txt
.venv/bin/python feature_search.py mydata.csv --target label --max-features 5
```

Feature columns must be numeric. Add `--regression` for a numeric target, and `--time-order` if the
rows are a recording over time. It prints each method's chosen features and test score, then a
summary with the cost.

For example, this is the summary for scikit-learn's breast cancer data (569 rows, 30 features, keeping
at most 5):

```
Average over 3 outer folds (balanced_accuracy):
                   test_mean  test_worst  subsets_scored  seconds
method
all features           0.951       0.935           0.000    0.000
importance             0.935       0.920           0.000    0.060
forward                0.945       0.935         140.000   22.460
backward               0.953       0.937         450.000   69.978
GA                     0.955       0.947        1405.333  205.313
random, GA budget      0.943       0.930        1405.333  206.044
```

The gaps are small: 0.955 against 0.953 is a tie, not a win for the GA. The seconds are per fold, and
the whole run took 25 minutes on a busy laptop. Use `--trees 10` or `--folds 2` for a faster look.

## Test 1: synthetic data

Each dataset has 4 hidden signals plus noise, 500 training rows and 2,000 test rows. Each method
keeps 4 features, and the model is `KNeighborsClassifier(15)`. There are three cases, with 20
datasets each at 20 and at 60 features:

- **Separate:** each signal is one feature that helps by itself.
- **Overlapping:** each signal is measured by 3 similar features.
- **Paired:** signals only help in pairs. The label depends on `s1*s2 + s3*s4`.

![Datasets where all 4 signals were found](figures/signals_found.png)

Mean test balanced accuracy and cost at 60 features:

| Method | Separate | Overlapping | Paired | Subsets scored | Seconds |
|---|---|---|---|---|---|
| All 60 features | 0.711 | 0.839 | 0.543 | none | none |
| Importance | 0.928 | 0.783 | 0.565 | none | 0.4 |
| Forward | 0.928 | 0.880 | 0.542 | 234 | 3 |
| Backward | 0.928 | 0.881 | **0.848** | 1,820 | 44 to 49 |
| GA | 0.917 | 0.881 | 0.753 | about 1,400 | 14 to 16 |
| Random search | 0.816 | 0.836 | 0.675 | about 1,400 | 22 to 24 |

**Importance fails on overlapping features.** It ranks features one by one, so it keeps several
copies of the strongest signals and leaves out weaker ones.

**Forward greedy fails on pairs.** In the paired case no single feature helps, so its first pick is
close to a guess. It found all 4 signals in 2 of 20 datasets at 20 features, and in none at 60.

**The GA can find pairs, but not always.** It scores whole subsets, so it does not need each feature
to help alone. It found all 4 signals in 18 of 20 paired datasets at 20 features and 9 of 20 at 60.
Random search with the same budget managed 6 and 0.

**Backward greedy found all 4 signals in every dataset.** It starts with all partners present, so it
sees the damage when it drops one.

At 20 features backward was also cheaper than the GA: 200 subsets against about 1,170. Its cost
grows with the square of the number of features, though. Stopping at 4 features takes 1,820 subsets
from 60 features and would take 20,090 from 200. The GA's cost is set mainly by its population size
and number of generations. I did not test beyond 60 features, so whether the GA still finds good
subsets there is an open question.

## Test 2: robot sensors

[Wall-Following Robot Navigation](https://archive.ics.uci.edu/dataset/194) (UCI, OpenML id 1497)
has 5,456 readings from 24 ultrasound sensors around a robot, each labelled with one of 4 moves.

The labels follow a fixed rule. UCI publishes a "front" and a "left" distance for each row. Front
equals the smallest of US11 to US15, and left equals the smallest of US18 to US20. Three thresholds
on those distances reproduce all 5,456 labels:

```
front <= 0.900  -> Sharp-Right-Turn
left  <= 0.494  -> Slight-Right-Turn
left  <= 0.901  -> Move-Forward
otherwise       -> Slight-Left-Turn
```

So 8 sensors are relevant and 16 are never used by the rule. This is a feature-selection test, not a
study of how many sensors a robot needs.

The model is a random forest with 100 trees. Neighbouring readings are very similar, so splits
follow time: each fifth of the recording is the test block once. With all sensors, shuffled
cross-validation gives 0.991 and time-ordered gives 0.978, so shuffling looks optimistic.

Averages over the 5 test blocks (balanced accuracy):

| Method | Sensors kept | Rule sensors found | Test | Worst block | Subsets scored |
|---|---|---|---|---|---|
| All sensors | 24 | 8 | 0.978 | 0.945 | none |
| Rule sensors (reference) | 8 | 8 | 0.981 | 0.948 | none |
| Importance, 4 | 4 | 4 | 0.929 | 0.840 | none |
| Forward, 4 | 4 | 4 | 0.947 | 0.911 | 90 |
| Backward, 4 | 4 | 4 | 0.962 | 0.919 | 290 |
| GA, max 4 | 4 | 4 | 0.961 | 0.919 | 1,267 |
| Random search, 4 | 4 | 3.8 | 0.944 | 0.884 | 1,267 |
| Importance, 8 | 8 | 5.4 | 0.972 | 0.951 | none |
| Forward, 8 | 8 | 6.4 | 0.979 | 0.943 | 164 |
| Backward, 8 | 8 | 6.6 | 0.981 | 0.948 | 264 |
| GA, max 8 | 7.0 | 6.0 | 0.983 | 0.954 | 1,445 |
| Random search, 8 | 8 | 5.4 | 0.974 | 0.933 | 1,445 |
| GA, no limit | 14.4 | 7.4 | 0.981 | 0.948 | 1,435 |

![Times each sensor was picked](figures/sensors_picked.png)

- **With 4 sensors, backward and the GA tied,** and backward scored about a quarter as many subsets.
- **Forward chose the same 4 sensors as the GA in 4 of 5 blocks.** Its lower average comes from one
  block, where it scored 0.911 and the GA 0.983.
- **With 8 sensors, forward, backward and the GA were too close to call.**
- **A good score does not prove every feature matters.** With no limit, the GA also kept 4 to 9
  sensors that the rule never uses.

## What I would do

1. **Start with forward.** It is cheap and often enough.
2. **Run backward too if you can afford it,** especially if features may only work together.
3. **Try the GA** when backward is too slow, or when you want at most N features rather than exactly
   N. Compare it with random search on the same budget.
4. **Treat importance as a first look,** not a final choice, when features overlap.

## Limits

- The synthetic cases are simple on purpose, use one model (nearest neighbours) and go up to 60
  features. Real data mixes these cases.
- I used one GA setting and did not tune it. A larger population or more generations may find more,
  at a higher cost.
- The robot test is one recording with five blocks, and the blocks share training data. Refitting
  the forest with 10 other seeds moved scores by 0.002 to 0.005 (standard deviation), so read small
  gaps as ties.
- Times are from one laptop with several jobs running in parallel. Use them only to compare methods.

## Reproduce the results

```bash
.venv/bin/python synthetic.py   # about 21 minutes, writes results_synthetic.json
.venv/bin/python robot.py       # several hours, writes results_robot.json
.venv/bin/python analyze.py     # about 2 minutes, prints the tables and draws the figures
```

Add `--quick` for a smaller check that the code runs. It took about 1 minute for `synthetic.py` and
22 minutes for `robot.py`. The saved robot
results were produced in two runs of the same functions: the GA searches first, then the other
methods.

If you use the robot data yourself: the OpenML class codes do not follow the order in its
description. Checked against the UCI file, 1 = Move-Forward, 2 = Sharp-Right-Turn,
3 = Slight-Left-Turn and 4 = Slight-Right-Turn.

## Data credit

Freire, A., Veloso, M., & Barreto, G. (2009). Wall-Following Robot Navigation Data [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C57C8W

---

Dharunkumar Senthilkumar ([@Dharun235](https://github.com/Dharun235)). Code and text were
prepared with help from Claude Code.
