
"""Compare four stance classification models.

Run from the repository root:
    python3 src/compare_models.py

Outputs:
    results/model_comparison.csv
    figures/model_comparison.png
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from common import (
    ROOT,
    load_data,
    split_data,
    metric_row,
)

from softmax import SoftmaxScratch, make_features


def main():

    # 1. Load and split the dataset
    df = load_data()
    train, val = split_data(df)

    print("Total examples:", len(df))
    print("Training examples:", len(train))
    print("Validation examples:", len(val))

    # 2. Create unigram Bag-of-Words features
    X_train, X_val, vectorizer = make_features(
        train, val, ngrams=1
    )

    y_train = train.Stance.to_numpy()
    y_val = val.Stance.to_numpy()

    print("Vocabulary size:", len(vectorizer.vocabulary_))

    # 3. Define the models
    models = {
        "M0 Majority": DummyClassifier(
            strategy="most_frequent"
        ),

        "M1 Softmax": SoftmaxScratch(
            learning_rate=0.5,
            regularization=0.01,
            epochs=500
        ),

        "M2 Naive Bayes": MultinomialNB(
            alpha=1.0
        ),

        "M3 Linear SVM": LinearSVC(
            C=1.0,
            max_iter=10000,
            random_state=42
        )
    }

    # 4. Train and evaluate
    results = []

    for name, model in models.items():

        print("\nTraining:", name)

        model.fit(X_train, y_train)

        train_predictions = model.predict(X_train)
        val_predictions = model.predict(X_val)

        train_metrics = metric_row(
            name, y_train, train_predictions
        )

        val_metrics = metric_row(
            name, y_val, val_predictions
        )

        results.append({
            "model": name,
            "train_favg": train_metrics["f_avg"],
            "val_favg": val_metrics["f_avg"],
            "train_accuracy": train_metrics["accuracy"],
            "val_accuracy": val_metrics["accuracy"]
        })

    # 5. Display results
    results_df = pd.DataFrame(results)

    print("\nMODEL COMPARISON RESULTS")
    print(results_df.to_string(index=False))

    # 6. Create output folders
    results_dir = ROOT / "results"
    figures_dir = ROOT / "figures"

    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # 7. Save numerical results
    results_df.to_csv(
        results_dir / "model_comparison.csv",
        index=False
    )

    # 8. Generate comparison plot
    names = results_df["model"].to_numpy()
    train_f1 = results_df["train_favg"].to_numpy()
    val_f1 = results_df["val_favg"].to_numpy()

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        x - width / 2,
        train_f1,
        width,
        label="Training Favg"
    )

    ax.bar(
        x + width / 2,
        val_f1,
        width,
        label="Validation Favg"
    )

    ax.set_ylabel("Favg")
    ax.set_title("Comparison of Stance Classification Models")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        figures_dir / "model_comparison.png",
        dpi=200
    )

    plt.close(fig)

    print("\nSaved:")
    print(results_dir / "model_comparison.csv")
    print(figures_dir / "model_comparison.png")


if __name__ == "__main__":
    main()
