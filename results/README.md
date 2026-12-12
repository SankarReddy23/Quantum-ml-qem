# Results by measurement budget

[Regression scores](regression/scores.csv) · [Held-out predictions](regression/predictions.csv) · [MAE figure](regression/comparison.pdf) · [Classification metrics](classification/metrics.csv)

For each budget, the first eight rows are learned models. The remaining rows are baselines. The row number matches the corresponding PDF page. Each page contains a confusion matrix and ROC curve. Matrices use actual classes on rows and predicted classes on columns, with the negative class first.

MAE is in cut units. The four percentage columns refer to the decision that the expected cut exceeds half the edges. The CSV stores these rates as fractions. A smaller MAE and a larger ROC AUC are desirable.

## 6,144 simulated shots

[View matrices and ROC curves](classification/Evaluation_6144.pdf)

| Page | Method | MAE | Accuracy | Precision | Recall | F1 | ROC AUC |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | SVR | 0.11189 | 91.47% | 92.37% | 84.62% | 88.32% | 0.9691 |
| 2 | SVR + MLP stack | 0.11407 | 91.07% | 92.61% | 83.22% | 87.66% | 0.9699 |
| 3 | SVR + MLP mean | 0.11817 | 90.73% | 91.71% | 83.22% | 87.26% | 0.9686 |
| 4 | Linear regression | 0.14693 | 89.47% | 91.90% | 79.37% | 85.18% | 0.9686 |
| 5 | MLP | 0.14796 | 88.40% | 88.42% | 80.07% | 84.04% | 0.9555 |
| 6 | Random forest | 0.15883 | 91.33% | 92.34% | 84.27% | 88.12% | 0.9645 |
| 7 | Histogram boosting | 0.16971 | 88.87% | 87.57% | 82.52% | 84.97% | 0.9492 |
| 8 | Gradient boosting | 0.17715 | 88.73% | 93.71% | 75.52% | 83.64% | 0.9587 |
| 9 | Unmitigated | 0.22849 | 94.73% | 92.72% | 93.53% | 93.12% | 0.9900 |
| 10 | Readout only | 0.17031 | 94.73% | 92.72% | 93.53% | 93.12% | 0.9898 |
| 11 | Linear ZNE | 0.16119 | 92.53% | 89.52% | 91.08% | 90.29% | 0.9821 |

## 2,048 simulated shots

[View matrices and ROC curves](classification/Evaluation_2048.pdf)

| Page | Method | MAE | Accuracy | Precision | Recall | F1 | ROC AUC |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | SVR | 0.12216 | 90.27% | 89.89% | 83.92% | 86.80% | 0.9644 |
| 2 | SVR + MLP stack | 0.12457 | 89.93% | 91.19% | 81.47% | 86.06% | 0.9640 |
| 3 | SVR + MLP mean | 0.12864 | 90.13% | 90.46% | 82.87% | 86.50% | 0.9629 |
| 4 | Linear regression | 0.15062 | 89.33% | 90.71% | 80.24% | 85.16% | 0.9664 |
| 5 | MLP | 0.15683 | 87.73% | 87.02% | 79.72% | 83.21% | 0.9493 |
| 6 | Random forest | 0.16651 | 89.80% | 89.90% | 82.52% | 86.05% | 0.9579 |
| 7 | Histogram boosting | 0.17205 | 86.93% | 83.81% | 81.47% | 82.62% | 0.9438 |
| 8 | Gradient boosting | 0.18128 | 86.93% | 91.23% | 72.73% | 80.93% | 0.9510 |
| 9 | Unmitigated | 0.22986 | 93.53% | 91.02% | 92.13% | 91.57% | 0.9848 |
| 10 | Readout only | 0.17323 | 93.53% | 91.02% | 92.13% | 91.57% | 0.9846 |

ZNE uses 2,048 shots at each of three noise levels, so it appears only in the 6,144-shot report. The other methods use one noise level. The smaller sample is part of the larger one.

The prediction columns combine model identifiers with shot counts. For example, `Stack6144` is the stacked SVR and MLP estimate. Use `circuit_id` to join predictions with [circuit metadata](../data/aer/circuits.csv). The metrics table maps identifiers to method names. TN, FP, FN and TP are counts.

Run `python src/classify.py` from the repository root to generate per-method PNGs, `class_predictions.csv` and `roc_points.csv` in `results/classification/details/`. These additional files are generated locally to avoid duplicating the reports. See the [setup guide](../docs/reproduce.md).
