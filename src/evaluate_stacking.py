"""Run from the repository root with python src/evaluate_stacking.py.

Scores above zero predict a positive ideal expectation. The ROC uses the
continuous estimates. Outputs go to results/stacking_evaluation/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression

from models.common import load_split
from run_models import MODELS

REFERENCE = "SVR + MLP stacking"
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "stacking_evaluation"


def predict_models():
    train, test, scaled_train, scaled_test, y_train, y_test, noisy = load_split()
    predictions = {}
    for name, (scaled, constructor) in MODELS.items():
        model = constructor()
        model.fit(scaled_train if scaled else train, y_train)
        predictions[name] = model.predict(scaled_test if scaled else test)

    svr, mlp = "SVR (RBF kernel)", "MLP (Neural Net)"
    predictions["SVR + MLP averaging"] = (predictions[svr] + predictions[mlp]) / 2
    stack = StackingRegressor(
        estimators=[("svr", MODELS[svr][1]()), ("mlp", MODELS[mlp][1]())],
        final_estimator=LinearRegression(),
        cv=5,
    )
    stack.fit(scaled_train, y_train)
    predictions[REFERENCE] = stack.predict(scaled_test)
    predictions["Unmitigated baseline"] = noisy
    return y_test, predictions


def evaluate(y, predictions):
    actual = y > 0
    rows, curves, matrices = [], {}, {}
    for name, score in predictions.items():
        positive = score > 0
        matrix = metrics.confusion_matrix(actual, positive, labels=[False, True])
        tn, fp, fn, tp = matrix.ravel()
        matrices[name] = matrix
        curves[name] = metrics.roc_curve(actual, score)[:2]
        rows.append({
            "model": name,
            "MAE": metrics.mean_absolute_error(y, score),
            "RMSE": np.sqrt(metrics.mean_squared_error(y, score)),
            "R2": metrics.r2_score(y, score),
            "accuracy": metrics.accuracy_score(actual, positive),
            "precision": metrics.precision_score(actual, positive, zero_division=0),
            "recall": metrics.recall_score(actual, positive, zero_division=0),
            "f1_score": metrics.f1_score(actual, positive, zero_division=0),
            "roc_auc": metrics.roc_auc_score(actual, score),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
    scores = pd.DataFrame(rows).set_index("model").sort_values("MAE")
    return scores, curves, matrices


def save_plots(scores, curves, matrices):
    comparators = scores.index.drop(REFERENCE)
    fig, axes = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
    fig.suptitle("ROC curves for positive ideal expectation")
    for ax, name in zip(axes.flat, comparators):
        ax.plot([0, 1], [0, 1], ":", color="gray")
        for model, label, style in [(name, "Comparator", "-"), (REFERENCE, "Stacking", "--")]:
            ax.step(*curves[model], where="post", linestyle=style,
                    label=f"{label} AUC {scores.loc[model, 'roc_auc']:.4f}")
        ax.set(title=name, xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(loc="lower right")
    for ax in axes.flat[len(comparators):]:
        ax.set_visible(False)
    fig.savefig(OUTPUT / "roc_curves.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
    fig.suptitle("Confusion matrices for predicted expectation sign")
    maximum = max(matrix.max() for matrix in matrices.values())
    for ax, name in zip(axes.flat, scores.index):
        display = metrics.ConfusionMatrixDisplay(matrices[name], display_labels=["≤ 0", "> 0"])
        display.plot(ax=ax, colorbar=False, cmap="Blues", values_format="d",
                     im_kw={"vmin": 0, "vmax": maximum})
        ax.set_title(name)
    fig.savefig(OUTPUT / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def main():
    y, predictions = predict_models()
    scores, curves, matrices = evaluate(y, predictions)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    measures = scores.drop(columns=["TN", "FP", "FN", "TP"])
    differences = measures.subtract(measures.loc[REFERENCE], axis="columns")
    scores.join(differences.add_suffix("_minus_stacking")).to_csv(OUTPUT / "metrics.csv")
    save_plots(scores, curves, matrices)
    print(f"Evaluated {len(y)} held-out circuits. Positive class: ideal expectation > 0.")
    print(scores.round(4).to_string())
    print(f"Saved metrics and figures in {OUTPUT}")


if __name__ == "__main__":
    main()
