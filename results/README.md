# Results by measurement budget

[Regression scores](regression/scores.csv) · [Held-out predictions](regression/predictions.csv) · [MAE figure](regression/comparison.pdf) · [Classification metrics](classification/metrics.csv)

For each budget, the first eight rows are learned models. The remaining rows are baselines. The row number matches the corresponding PDF page. Each page contains a confusion matrix and ROC curve. Matrices use actual classes on rows and predicted classes on columns, with the negative class first.

MAE is in cut units. The five percentage columns refer to the decision that the expected cut exceeds half the edges. The CSV stores these rates as fractions. A smaller MAE and a larger ROC AUC are desirable.

## 6,144 simulated shots

[View matrices and ROC curves](classification/Evaluation_6144.pdf)

| Page | Method | MAE | Accuracy | Precision | Recall | F1 | ROC AUC |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | SVR | 0.11189 | 91.47% | 92.37% | 84.62% | 88.32% | 96.913% |
| 2 | SVR + MLP stack | 0.11407 | 91.07% | 92.61% | 83.22% | 87.66% | 96.991% |
| 3 | SVR + MLP mean | 0.11817 | 90.73% | 91.71% | 83.22% | 87.26% | 96.860% |
| 4 | Linear regression | 0.14693 | 89.47% | 91.90% | 79.37% | 85.18% | 96.863% |
| 5 | MLP | 0.14796 | 88.40% | 88.42% | 80.07% | 84.04% | 95.553% |
| 6 | Random forest | 0.15883 | 91.33% | 92.34% | 84.27% | 88.12% | 96.449% |
| 7 | Histogram boosting | 0.16971 | 88.87% | 87.57% | 82.52% | 84.97% | 94.916% |
| 8 | Gradient boosting | 0.17715 | 88.73% | 93.71% | 75.52% | 83.64% | 95.874% |
| 9 | Unmitigated | 0.22849 | 94.73% | 92.72% | 93.53% | 93.12% | 99.002% |
| 10 | Readout only | 0.17031 | 94.73% | 92.72% | 93.53% | 93.12% | 98.978% |
| 11 | Linear ZNE | 0.16119 | 92.53% | 89.52% | 91.08% | 90.29% | 98.207% |

## 2,048 simulated shots

[View matrices and ROC curves](classification/Evaluation_2048.pdf)

| Page | Method | MAE | Accuracy | Precision | Recall | F1 | ROC AUC |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | SVR | 0.12216 | 90.27% | 89.89% | 83.92% | 86.80% | 96.438% |
| 2 | SVR + MLP stack | 0.12457 | 89.93% | 91.19% | 81.47% | 86.06% | 96.397% |
| 3 | SVR + MLP mean | 0.12864 | 90.13% | 90.46% | 82.87% | 86.50% | 96.289% |
| 4 | Linear regression | 0.15062 | 89.33% | 90.71% | 80.24% | 85.16% | 96.644% |
| 5 | MLP | 0.15683 | 87.73% | 87.02% | 79.72% | 83.21% | 94.926% |
| 6 | Random forest | 0.16651 | 89.80% | 89.90% | 82.52% | 86.05% | 95.790% |
| 7 | Histogram boosting | 0.17205 | 86.93% | 83.81% | 81.47% | 82.62% | 94.383% |
| 8 | Gradient boosting | 0.18128 | 86.93% | 91.23% | 72.73% | 80.93% | 95.098% |
| 9 | Unmitigated | 0.22986 | 93.53% | 91.02% | 92.13% | 91.57% | 98.483% |
| 10 | Readout only | 0.17323 | 93.53% | 91.02% | 92.13% | 91.57% | 98.459% |

ZNE uses 2,048 shots at each of three noise levels, so it appears only in the 6,144-shot report. The other methods use one noise level. The smaller sample is part of the larger one.

The prediction columns combine model identifiers with shot counts. For example, `Stack6144` is the stacked SVR and MLP estimate. Use `circuit_id` to join predictions with [circuit metadata](../data/aer/circuits.csv). The metrics table maps identifiers to method names. TN, FP, FN and TP are counts.

Run `python src/classify.py` from the repository root to generate per-method PNGs, `class_predictions.csv` and `roc_points.csv` in `results/classification/details/`. These additional files are generated locally to avoid duplicating the reports. See the [setup guide](../docs/reproduce.md).

## Paper checks

The [conference draft](../paper/QAOA_Corrected.pdf) uses the [saved benchmark](https://github.com/SankarReddy23/Quantum-ml-qem/tree/ba4fbf461ecdca0574020128bfcd349fa109ec6c). Author details remain placeholders.

- [Topology counts by fold](paper/topologies.csv) show 9, 11, 23, 25 and 25 distinct topologies for 4–8 vertices. The 25 eight-vertex graphs occupy five folds with 7, 4, 5, 5 and 4 groups respectively.
- [Sensitivity and paired intervals](paper/sensitivity.csv) cover all 11 methods at 6,144 shots. Positive accuracy and F1 differences favor raw sampling. The raw advantage over SVR was 4.80 percentage points for F1 (95% interval 2.85–6.96).
- SVR reduced absolute error on 1,046 circuits and increased it on 454, with zero exact ties. Clipping three out-of-range SVR estimates to the allowable cut range reduced MAE from 0.11189 to 0.11164. Clipping all methods preserved their MAE ranking.
- The eight-qubit MAE difference (SVR minus ZNE) was 0.00231 cut units, with a 95% interval of −0.02540 to 0.03127. SVR MAE rose from 0.07788 at depth one to 0.15773 at depth three across sizes.

See [methods](../docs/methods.md) for the interval assumptions and [reproduction instructions](../docs/reproduce.md) for the commands.
