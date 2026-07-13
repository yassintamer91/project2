

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score,
)

RANDOM_STATE = 42
sns.set_style("whitegrid")


# ---------------------------------------------------------------------
# STEP 1 — INPUT: Load and understand the dataset
# ---------------------------------------------------------------------
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)

    print("=" * 60)
    print("STEP 1: RAW MATERIAL — The Iris Benchmark")
    print("=" * 60)
    print(f"Samples   : {df.shape[0]}")
    print(f"Features  : {iris.feature_names}")
    print(f"Classes   : {list(iris.target_names)}")
    print("\nFirst 5 rows:")
    print(df.head())
    print("\nClass balance:")
    print(df["species"].value_counts())
    print("\nSummary statistics:")
    print(df.describe())

    return iris.data, iris.target, iris.feature_names, iris.target_names, df


# ---------------------------------------------------------------------
# STEP 2 — PROCESS: Scale, split, train
# ---------------------------------------------------------------------
def scale_features(X):
    """The Gatekeeper Rule: StandardScaler -> mean=0, variance=1."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def split_data(X, y):
    """Structural Integrity: shuffle + split into train/test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, shuffle=True, stratify=y
    )
    print("\n" + "=" * 60)
    print("STEP 2: STRUCTURAL INTEGRITY — Train/Test Split")
    print("=" * 60)
    print(f"Training samples: {len(X_train)}  |  Testing samples: {len(X_test)}")
    return X_train, X_test, y_train, y_test


def find_optimal_k(X_train, y_train, X_test, y_test, k_range=range(1, 21)):
    """Tuning the Engine: sweep K, plot the error-rate elbow curve."""
    error_rates = []
    for k in k_range:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        error_rates.append(np.mean(preds != y_test))

    optimal_k = list(k_range)[int(np.argmin(error_rates))]

    plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), error_rates, marker="o", linestyle="--", color="steelblue")
    plt.axvline(optimal_k, color="orangered", linestyle=":", label=f"Optimal K = {optimal_k}")
    plt.title('Tuning the Engine: Choosing "K"')
    plt.xlabel("K Value")
    plt.ylabel("Error Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig("k_tuning_curve.png", dpi=150)
    plt.close()

    print("\n" + "=" * 60)
    print("STEP 3: TUNING THE ENGINE — Choosing K")
    print("=" * 60)
    print(f"Optimal K found: {optimal_k}  (lowest test error rate)")
    print("Saved plot -> k_tuning_curve.png")
    return optimal_k


def train_model(X_train, y_train, k):
    """The Workflow: Instantiate -> Fit -> ready to Predict."""
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------
# STEP 3 — OUTPUT: Predict and validate
# ---------------------------------------------------------------------
def evaluate_model(model, X_test, y_test, target_names):
    predictions = model.predict(X_test)

    acc = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="weighted")
    cm = confusion_matrix(y_test, predictions)

    print("\n" + "=" * 60)
    print("STEP 4: OUTPUT VALIDATION")
    print("=" * 60)
    print(f"Accuracy : {acc:.4f}")
    print(f"F1 Score (weighted): {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=target_names))

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.title("Confusion Matrix — KNN on Iris")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved plot -> confusion_matrix.png")

    return acc, f1, cm


# ---------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------
def main():
    X, y, feature_names, target_names, df = load_data()
    X_scaled, scaler = scale_features(X)
    X_train, X_test, y_train, y_test = split_data(X_scaled, y)

    optimal_k = find_optimal_k(X_train, y_train, X_test, y_test)
    model = train_model(X_train, y_train, optimal_k)

    evaluate_model(model, X_test, y_test, target_names)

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE — Model trained, tested, and validated.")
    print("=" * 60)


if __name__ == "__main__":
    main()
