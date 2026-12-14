# Learning to mitigate errors in QAOA Max-Cut circuits

How accurately can a classical model estimate the expected cut of a graph it has never seen? This study evaluates eight regressors on **1,500 Qiskit Aer simulations** of the Quantum Approximate Optimization Algorithm (QAOA). All circuits use fixed angles and synthetic noise. No physical quantum processor was used.

[Six-page conference draft](paper/QAOA_Corrected.pdf) · [Editable Word draft](paper/QAOA_Corrected.docx) · [Notebook](QAOA_Aer.ipynb) · [Methods](docs/methods.md) · [All results](results/README.md) · [File guide and setup](docs/reproduce.md)

## Two questions, two different outcomes

**How close is the estimate to the ideal cut?** At 6,144 simulated shots per circuit, support vector regression (SVR) reduced mean absolute error by **51.03%** versus the raw estimate and **30.58%** versus linear zero-noise extrapolation (ZNE). The stacked ensemble had the lowest root mean squared error.

**Does the expected cut exceed half the edges?** A random partition cuts half the edges on average. The unmitigated estimate and readout correction each classified **94.73%** of circuits correctly. SVR led the eight learned models at **91.47%**. Improving a numerical estimate can still move it across the wrong side of a decision threshold.

| Method | MAE ↓ | RMSE ↓ | Accuracy ↑ | ROC AUC ↑ |
|---|---:|---:|---:|---:|
| Unmitigated | 0.22849 | 0.37617 | 94.73% | 99.002% |
| Readout correction | 0.17031 | 0.29766 | 94.73% | 98.978% |
| Linear ZNE | 0.16119 | 0.27998 | 92.53% | 98.207% |
| SVR | **0.11189** | 0.19387 | 91.47% | 96.913% |
| Stacked SVR + MLP | 0.11407 | **0.19224** | 91.07% | 96.991% |

The pooled ranking changes at eight qubits. ZNE achieved **0.18084 MAE** and SVR **0.18316**. The paired 95% interval for SVR minus ZNE includes zero, so the data do not establish a clear advantage at this size.

Raw sampling made 79 screening errors and SVR made 128. The accuracy difference was **3.27 percentage points** in favor of raw sampling (95% topology bootstrap interval 1.83–4.75). [See the sensitivity checks and fold counts](results/README.md#paper-checks).

![Mean absolute error in expected cut size for eight regressors and three baselines](results/regression/comparison.png)

## Explore the experiment

- [Regression scores](results/regression/scores.csv) include MAE, RMSE, R² and paired bootstrap intervals.
- [Classification metrics](results/classification/metrics.csv) include accuracy, precision, recall, F1, ROC AUC and confusion counts.
- Open the confusion matrices and ROC curves for [6,144 shots](results/classification/Evaluation_6144.pdf) or [2,048 shots](results/classification/Evaluation_2048.pdf). Each method has its own page.
- [Reproduce the results](docs/reproduce.md) from the saved predictions or rerun the full simulation with Python 3.12.

The benchmark spans 4–8 qubits, depths 1–3 and five synthetic noise profiles. Five-fold evaluation keeps all relabelings of each of 93 graph topologies in the same fold. Each test fold contains 300 circuits. Equal shot counts exclude training and calibration costs. This experiment measures expected cut size at given angles, without optimizing the angles or measuring hardware speed.

## Future work

Validate physics-informed regression on independently generated graphs, repeat the study with different sampling seeds and test sensitivity to measured device noise. The current comparison covers the eight regressors listed in the [results guide](results/README.md).
