"""Pick 4 of a robot's 24 distance sensors with GAFeatureSelectionCV."""
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, train_test_split
from sklearn_genetic import GAFeatureSelectionCV
from sklearn_genetic.plots import plot_fitness_evolution

# 1. Load the data: 24 sensor readings per row, and the move the robot made.
X, y = fetch_openml(data_id=1497, as_frame=True, return_X_y=True)
X.columns = [f"US{i}" for i in range(1, 25)]

# 2. Keep the time order: train on the first 80%, test on the last 20%.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 3. Search for the best set of at most 4 sensors, using the training data only.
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
print("Selected sensors:", selected)

# 4. Compare all 24 sensors with the selected ones on the test data.
for name, columns in [("All 24 sensors", list(X.columns)), ("Selected sensors", selected)]:
    model.fit(X_train[columns], y_train)
    score = balanced_accuracy_score(y_test, model.predict(X_test[columns]))
    print(f"{name}: test balanced accuracy {score:.3f}")

# 5. See how the search improved over the generations.
plot_fitness_evolution(ga)
plt.savefig("fitness.png", dpi=150, bbox_inches="tight")
