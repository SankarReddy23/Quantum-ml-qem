"""Run from the repository root. All labels and curves use pooled out-of-fold estimates."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

output = Path("results/classification")
output.mkdir(exist_ok=True, parents=True)
extra = output / "details"
extra.mkdir(exist_ok=True)
c = pd.read_csv("data/aer/circuits.csv")
p = pd.read_csv("results/regression/predictions.csv")
s = pd.read_csv("results/regression/scores.csv")
assert p.ideal.notna().all() and (p.notna()).all().all()
assert len(c) == len(p) == 1500 and c.circuit_id.is_unique
assert c.circuit_id.equals(p.circuit_id) and c.graph_id.equals(p.graph_id)
assert np.allclose(p.ideal, c.ideal) and (c.n_edges > 0).all()
assert p.groupby("group").fold.nunique().max() == 1 and p.group.nunique() == 93
names = {
    "SVR": "SVR",
    "Stack": "SVR + MLP stack",
    "Average": "SVR + MLP mean",
    "Linear": "Linear regression",
    "MLP": "MLP",
    "RF": "Random forest",
    "HistGB": "Histogram boosting",
    "GB": "Gradient boosting",
    "Raw": "Unmitigated",
    "Readout": "Readout only",
    "ZNE": "Linear ZNE",
}
y = (c.ideal / c.n_edges > 0.5).astype(int)
out = p[["circuit_id", "graph_id", "fold", "group", "ideal"]].copy()
out["edges"] = c.n_edges
out["positive"] = y
rows = []
curves = []
for budget in [6144, 2048]:
    with PdfPages(
        output / f"Evaluation_{budget}.pdf", metadata={"CreationDate": None}
    ) as pdf:
        for k, title in names.items():
            key = k + str(budget)
            if key not in p:
                continue
            z = (p[key] / c.n_edges).round(12)
            label = (z > 0.5).astype(int)
            out[key + "_score"] = z
            out[key + "_class"] = label
            mat = confusion_matrix(y, label, labels=[0, 1])
            tn, fp, fn, tp = mat.ravel()
            acc, prec, rec, f1 = [
                f(y, label)
                for f in [accuracy_score, precision_score, recall_score, f1_score]
            ]
            a = roc_auc_score(y, z)
            x, t, h = roc_curve(y, z, drop_intermediate=False)
            assert np.isclose(auc(x, t), a) and np.isclose(acc, (tn + tp) / 1500)
            curves.append(
                pd.DataFrame(
                    {"model": k, "shots": budget, "FPR": x, "TPR": t, "threshold": h}
                )
            )
            reg = s[(s.model == k) & (s.shots == budget)].iloc[0]
            assert np.isclose(reg.MAE, abs(c.ideal - p[key]).mean())
            rows.append(
                {
                    "model": k,
                    "method": title,
                    "shots": budget,
                    "accuracy": acc,
                    "precision": prec,
                    "recall": rec,
                    "F1": f1,
                    "AUC": a,
                    "TN": tn,
                    "FP": fp,
                    "FN": fn,
                    "TP": tp,
                    "MAE": reg.MAE,
                    "RMSE": reg.RMSE,
                    "R2": reg.R2,
                }
            )
            fig, (l, r) = plt.subplots(1, 2, figsize=(10, 6))
            fig.subplots_adjust(
                top=0.77, bottom=0.23, left=0.085, right=0.965, wspace=0.32
            )
            fig.text(0.06, 0.91, title, fontsize=19, weight="bold", color="#153654")
            fig.text(
                0.06,
                0.85,
                f"{budget:,} shots per circuit    /    1,500 held-out estimates    /    93 graph topologies",
                fontsize=11,
            )
            l.imshow(mat, cmap="Blues", vmin=0, vmax=950)
            for i in range(2):
                for j in range(2):
                    l.text(
                        j,
                        i,
                        ["TN", "FP", "FN", "TP"][2 * i + j] + "\n" + str(mat[i, j]),
                        ha="center",
                        va="center",
                        fontsize=15,
                        color="white" if mat[i, j] > 500 else "#102640",
                    )
            for setter in [l.set_xticks, l.set_yticks]:
                setter([0, 1], ["≤ 50%", "> 50%"])
            l.set(
                xlabel="Predicted cut fraction",
                ylabel="Ideal cut fraction",
                title="Confusion matrix",
            )
            r.plot([0, 1], [0, 1], "--", color="gray")
            r.plot(x, t, color="#126588", lw=2, label=f"ROC AUC = {a:.4f}")
            r.scatter(
                [fp / (tn + fp)],
                [rec],
                color="#c34817",
                zorder=4,
                label="50% threshold",
            )
            r.set(
                xlim=(-0.02, 1.02),
                ylim=(-0.02, 1.02),
                xlabel="False positive rate",
                ylabel="True positive rate",
                title="ROC curve",
            )
            r.set_aspect("equal")
            r.legend(loc="lower right", frameon=False)
            fig.text(
                0.06,
                0.105,
                f"Accuracy   {acc:.2%}         Precision   {prec:.2%}         Recall   {rec:.2%}         F1   {f1:.2%}",
                fontsize=12,
                weight="bold",
            )
            fig.text(
                0.06,
                0.045,
                "Positive means the expected cut exceeds half of all edges. ROC uses the predicted cut fraction as a continuous score.",
                fontsize=10,
            )
            pdf.savefig(fig)
            fig.savefig(extra / f"{key}.png", dpi=160)
            plt.close(fig)
pd.DataFrame(rows).to_csv(output / "metrics.csv", index=False)
pd.concat(curves).to_csv(extra / "roc_points.csv", index=False)
out.to_csv(extra / "class_predictions.csv", index=False)
