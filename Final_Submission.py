from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

project_dir = Path(__file__).resolve().parent

features = [
    "fLength", "fWidth", "fSize", "fConc", "fConc1",
    "fAsym", "fM3long", "fM3Trans", "fAlpha", "fDist",
]

data = pd.read_csv(project_dir / "magic04.data", names=features + ["class"])

X = data[features]
y = data["class"].map({"h": 0, "g": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print(f"Training events: {len(X_train)}, test events: {len(X_test)}")

models = [
    ("Logistic regression", LogisticRegression(max_iter=1000)),
    ("K-nearest neighbors (k=5)", KNeighborsClassifier(n_neighbors=5)),
]

fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")

for (name, classifier), ax in zip(models, axes):
    model = make_pipeline(StandardScaler(), classifier)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    print(f"\n{name} accuracy: {accuracy_score(y_test, predictions):.2%}")
    print("Confusion matrix (rows = actual, columns = predicted; background, gamma):")
    print(matrix)

    ConfusionMatrixDisplay(
        matrix, display_labels=["Background", "Gamma"]
    ).plot(ax=ax, colorbar=False, values_format="d")
    ax.set_title(name)

fig.savefig(project_dir / "magic04.png", dpi=200)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")

for label, name in [(1, "Gamma"), (0, "Background")]:
    angles = X_train.loc[y_train == label, "fAlpha"]
    ax.hist(
        angles,
        bins=range(0, 91, 5),
        density=True,
        histtype="step",
        label=name,
    )

ax.set(
    title="Image orientation by event class",
    xlabel="Orientation angle, fAlpha (degrees)",
    ylabel="Probability density per degree",
)
ax.legend()

fig.savefig(project_dir / "magic04_alpha.png", dpi=200)
plt.close(fig)
