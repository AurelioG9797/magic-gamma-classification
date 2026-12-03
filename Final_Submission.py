from math import gamma
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

data_path = Path(__file__).with_name("magic04.data")


features = [
    "fLength", "fWidth", "fSize", "fConc", "fConc1",
    "fAsym", "fM3long", "fM3Trans", "fAlpha", "FDist"
]

data = pd.read_csv(str(data_path), names = features + ["class"])

print(data.head())
print("Rows And Columns:", data.shape)

X = data[features]
y = data["class"].map({"g": 1, "h": 0})

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size = 0.2, random_state = 42, stratify = y
                                                     )

print("Training shapes:", X_train.shape, y_train.shape)
print("Test shapes:", X_test.shape, y_test.shape)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000)),
])

model.fit(X_train, y_train)
prediction = model.predict(X_test)

print(f"Logistic Regression Accuracy: {accuracy_score(y_test, prediction):.2%}")
print(f"First 5 Predictions:", prediction[:5].tolist())
print(f"First 5 accurate labels:", y_test[:5].tolist())

forest = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=-1,
)

forest.fit(X_train, y_train)
forest_prediction = forest.predict(X_test)

print(f"logistical Regression Accuracy: {accuracy_score(y_test, prediction):.2%}")
print(f"Random Forest Accuracy: {accuracy_score(y_test, forest_prediction):.2%}")

print("\nLogistic Regression Confusion Matrix:")
print(confusion_matrix(y_test, prediction, labels=[0, 1]))

print("\nRandom Forest Confusion Matrix:")
print(confusion_matrix(y_test, forest_prediction, labels=[0, 1]))

fig, ax = plt.subplots(1, 2, figsize=(10, 5), layout = "constrained")

ConfusionMatrixDisplay.from_predictions(
    y_test, prediction, labels=[0, 1], display_labels=["Background", "Gamma"], ax=ax[0], colorbar=False,
)
ax[0].set_title("Logistic Reg")

ConfusionMatrixDisplay.from_predictions(
    y_test, forest_prediction, labels=[0, 1], display_labels=["Background", "Gamma"], ax=ax[1], colorbar=False,
)

ax[1].set_title("Random Forest")

plot_path = Path(__file__).with_name("magic04.png")
fig.savefig(plot_path, dpi=200)
plt.close(fig)
print(f"Saved Confusion Matrix: {plot_path}")

fig, ax = plt.subplots( figsize=(7, 5), layout = "constrained")

for name, classifier in [ ("Logistic Regression", model), ("Random Forest", forest) ]:
    gamma_scores = classifier.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, gamma_scores)
    auc = roc_auc_score(y_test, gamma_scores)
    gamma_recall = tpr[fpr <= .05].max()

    ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})")
    print(f"{name} gamma recall at <= 5% false positives: {gamma_recall:.2%}")

ax.plot([0, 1], [0, 1], "--", color="gray", label="Random Guesses")
ax.set(
    title="MAGIC Gamma Telescope Curves",
    xlabel="False Positive Rate (This is background events classified as Gamma)",
    ylabel="True Positive Rate (Gamma is detected)",
)
ax.legend()

roc_path = Path(__file__).with_name("magic04_roc.png")
fig.savefig(roc_path, dpi=200)
plt.close(fig)
print(f"Saved ROC Curve: {roc_path}")

fig, ax = plt.subplots( figsize=(7, 4), layout = "constrained")

for label, name in [(1, "Gamma"), (0, "Background")]:
    angles = X_train.loc[y_train == label, "fAlpha"]
    ax.hist(
        angles,
        bins = range(0, 91, 5),
        density =True,
        histtype="step",
        linewidth=1,
        label = name,
    )

ax.set(
    title="Image orientation by event class",
    xlabel="Orientation angle, fAlpha (degrees)",
    ylabel="Prob density per degree",
)

ax.legend()
fig.savefig(Path(__file__).with_name("magic04_alpha.png"), dpi=200)
plt.close(fig)