# Machine learning for quantum error mitigation in QAOA Max-Cut

How well can a classical regressor estimate the ideal expected cut from a noisy QAOA measurement on an unseen graph topology?

On **1,500 simulated circuits**, RBF support vector regression (SVR) reduced mean absolute error by **51.03%** relative to unmitigated measurements. It had the lowest MAE among the eight original ML approaches. The stacked model had the lowest RMSE. These are Qiskit Aer simulations with synthetic noise. We did not run a physical quantum processor.

## Results at 6,144 shots per circuit

Each single-setting method uses 6,144 shots at the base noise level. Linear zero-noise extrapolation (ZNE) uses 2,048 shots at each of three independently simulated noise levels. Errors are in units of cut size. Lower is better.

| Method | MAE | RMSE | MAE reduction vs. raw |
|---|---:|---:|---:|
| SVR | 0.11189 | 0.19387 | 51.03% |
| Stacked SVR and MLP | 0.11407 | 0.19224 | 50.08% |
| Averaged SVR and MLP | 0.11817 | 0.19622 | 48.28% |
| Linear regression | 0.14693 | 0.23157 | 35.69% |
| MLP | 0.14796 | 0.22554 | 35.24% |
| Random forest | 0.15883 | 0.26435 | 30.49% |
| Linear ZNE | 0.16119 | 0.27998 | 29.45% |
| Histogram gradient boosting | 0.16971 | 0.26137 | 25.73% |
| Readout correction | 0.17031 | 0.29766 | 25.46% |
| Gradient boosting | 0.17715 | 0.27762 | 22.47% |
| Unmitigated | 0.22849 | 0.37617 | 0.00% |

![Mean absolute error at equal shot budgets](results/comparison.png)

[All scores and uncertainty intervals](results/scores.csv) · [Per-circuit predictions](results/predictions.csv) · [PDF figure](results/comparison.pdf)

## Experiment design

- We reconstructed 125 graph instances with 4–8 qubits, QAOA depths 1–3 and four random angle draws per depth. The task estimates expected cut size at fixed angles. It does not measure optimization performance.
- All 1,500 Qiskit statevector references matched the original v2 ideal values within 6.4 × 10⁻¹⁴. New noisy estimates use Aer density matrices and multinomial sampling under five synthetic noise profiles.
- Five-fold cross-validation keeps each of 93 distinct graph topologies in a single fold, including relabeled copies. The stack uses grouped inner folds.
- SVR improved 69.73% of individual circuits. Its mean absolute error reduction was 0.11659 cut units, with a paired graph-bootstrap 95% interval of 0.09123–0.14323. This interval conditions on the fitted predictions and one sampling seed. Equal shot budgets do not establish a runtime advantage.

### Exploratory follow-up

A [centered regression model](src/extension.py) using readout correction and gate-noise features achieved **0.06798 MAE** (70.25% reduction) on the same folds. This model was developed during the analysis and needs validation on independent graphs and noise settings. [Breakdown by qubit count](results/extension.txt)

## Reproduce the experiment

From the repository root with Python 3.12 on Linux or macOS, run the following to verify the saved results. The check reconstructs angles, checks every circuit's sampled costs and the reported MAEs, checks topology separation and replays three circuits in Aer.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python src/verify.py
```

To regenerate the data and results, run the following in order. These commands overwrite generated files.

```bash
python src/recover.py
python src/simulate.py
python src/evaluate.py
python src/extension.py > results/extension.txt
python src/figure.py
python src/verify.py
```

[Interactive notebook](QAOA_Aer.ipynb) · [Methods and limitations](docs/methods.md) · [Circuit data](data/aer/circuits.csv) · [Sampled counts](data/aer/counts.jsonl.gz)

## Original project and provenance

The [original snapshot](legacy/) preserves the earlier scripts, proposal, charts and results. The old training scripts used v1, whose signed targets need clarification. The old ZNE script used ideal values to construct additional noise settings. Its scores are excluded from the new comparison. Run `python src/audit_v1.py` to reproduce the [historical ML scores](results/v1.txt). The original input files remain under data/raw and data/processed.

Related work includes Liao et al., [Machine Learning for Practical Quantum Error Mitigation](https://arxiv.org/abs/2309.17368).
