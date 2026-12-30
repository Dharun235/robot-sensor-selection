# Picking 4 of 24 robot sensors with GAFeatureSelectionCV

A robot follows a wall using 24 ultrasound sensors. Can we predict its next move from only 4 of them?

This tutorial answers that with `GAFeatureSelectionCV` from
[sklearn-genetic-opt](https://github.com/rodrigo-arenas/Sklearn-genetic-opt), which uses a genetic
algorithm to search for a good set of features.

**Result:** 4 sensors scored 0.975 on test data. All 24 scored 0.981.

## The data

[Wall-Following Robot Navigation](https://archive.ics.uci.edu/dataset/194) has 5,456 rows. Each row
has 24 distance readings and one of 4 moves: forward, slight left, slight right or sharp right.

Some moves are much rarer than others, so we score with **balanced accuracy**, which counts every
move equally.

```python
X, y = fetch_openml(data_id=1497, as_frame=True, return_X_y=True)
X.columns = [f"US{i}" for i in range(1, 25)]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
```

The rows are a recording over time, and neighbouring rows are almost the same. That is why we use
`shuffle=False`: the model trains on the first 80% and is tested on the last 20%.

## Search for the sensors

```python
model = RandomForestClassifier(n_estimators=50, class_weight="balanced", random_state=0)
ga = GAFeatureSelectionCV(
    model,
    cv=KFold(n_splits=3),
    scoring="balanced_accuracy",
    max_features=4,
    population_size=20,
    generations=15,
    n_jobs=-1,
    random_state=0,
)
ga.fit(X_train, y_train)
selected = list(X.columns[ga.support_])
```

- `max_features=4` is the limit on how many sensors it may keep.
- `population_size=20` is how many sensor sets it keeps in each round.
- `generations=15` is how many rounds it runs. Each round combines and changes the better sets.
- `ga.support_` marks the sensors it chose.

The search only sees the training data, so the test score stays fair.

## Result

The search chose **US12, US15, US19 and US20**.

| Sensors | Test balanced accuracy |
|---|---|
| All 24 | 0.981 |
| Selected 4 | 0.975 |

Dropping 20 sensors cost 0.006.

![Best cross-validation score per generation](fitness.png)

The best cross-validation score rose from 0.822 to 0.950 by generation 6, then stopped improving.

## Run it

```bash
git clone https://github.com/Dharun235/robot-sensor-selection && cd robot-sensor-selection
uv venv --python 3.12 && uv pip install -r requirements.txt
.venv/bin/python select_sensors.py
```

It took about a minute and a half on a laptop. Tested with sklearn-genetic-opt 0.18.0 and
scikit-learn 1.10.0.

## Keep in mind

- This is one recording of one robot, with one train/test split.
- The moves in this dataset follow a simple distance rule, so high scores are expected.
- The search is random. Another `random_state` may choose different sensors.

## Data credit

Freire, A., Veloso, M., & Barreto, G. (2009). Wall-Following Robot Navigation Data [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C57C8W

---

Dharunkumar Senthilkumar ([@Dharun235](https://github.com/Dharun235)). Code and text were
prepared with help from Claude Code.
