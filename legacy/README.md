# ML-QEM for QAOA Circuits — Final Year Project

Applying Machine-Learning-based Quantum Error Mitigation (ML-QEM), originally
proposed by Liao et al. (2023, IBM Quantum) for random and Trotterized-Ising
circuits, to **QAOA circuits for Max-Cut** — a practically important and
previously untested circuit class.

## Project structure

```
qaoa-mlqem-project/
├── data/
│   ├── raw/                     # original 900-circuit dataset (fixed noise profile)
│   │   └── qaoa_mlqem_dataset_v1.csv
│   └── processed/                # richer dataset: varying noise + graph structure
│       ├── qaoa_mlqem_dataset_v2.csv
│       └── qaoa_graphs_v2.csv    # Max-Cut graph edge list per circuit (for GNN)
├── src/
│   ├── generate_dataset.py       # physics-based QAOA + noise simulator (numpy, no Qiskit needed)
│   ├── run_models.py             # trains & evaluates all regression models
│   └── zne_baseline.py           # simulated Zero-Noise Extrapolation comparison
├── notebooks/                    # exploratory / Colab notebooks (add your .ipynb here)
├── results/
│   ├── results.csv               # MAE / RMSE / R2 per model
│   └── model_comparison.png      # comparison chart
├── docs/
│   └── Project_Summary.pdf       # project proposal / abstract
├── requirements.txt
└── README.md
```

## Problem statement

Quantum error mitigation (e.g. Zero-Noise Extrapolation, ZNE) reduces hardware
noise but at significant runtime cost (multiple circuit re-executions per
data point). ML-QEM instead trains a classical regression model once to
predict the noise-free expectation value from a single noisy measurement,
cutting mitigation overhead substantially. This was validated on random and
physics-simulation circuits, but not on QAOA — a variational, structurally
different circuit family used for real-world combinatorial optimization
(routing, scheduling, portfolio optimization).

**Research question:** Does ML-QEM generalize to QAOA Max-Cut circuits, and
which regression model performs best in this new setting?

## Setup

```bash
pip install -r requirements.txt
```

## Reproducing results

```bash
cd src
python generate_dataset.py   # (optional) regenerate the v2 dataset from scratch
python run_models.py         # trains all models, prints leaderboard, saves results/results.csv
python zne_baseline.py       # simulated ZNE comparison
```

## Results summary

| Model | MAE | Improvement vs. unmitigated baseline |
|---|---|---|
| Simulated ZNE (3-point Richardson) | 0.113 | +75.5% (at 3x circuit-execution cost) |
| SVR (RBF) | 0.364 | +20.9% |
| MLP | 0.378 | +17.7% |
| Linear Regression | 0.391 | +15.1% |
| Gradient Boosting | 0.392 | +14.7% |
| Random Forest | 0.398 | +13.4% |
| HistGradientBoosting | 0.419 | +9.0% |

ML-QEM models recover a substantial fraction of ZNE's accuracy at a fraction
of its hardware cost (1 circuit execution vs. 3), supporting the hypothesis
that ML-QEM generalizes beyond the circuit families in the original paper.

## Reference

H. Liao, D. S. Wang, I. Sitdikov, C. Salcedo, A. Seif, Z. K. Minev,
"Machine Learning for Practical Quantum Error Mitigation,"
arXiv:2309.17368 (2023), IBM Quantum.

## Notes on the dataset

- `data/raw/` — the original 900-circuit dataset used for the first round of
  experiments. Device noise parameters are fixed across all rows.
- `data/processed/` — a second, richer dataset (1500 circuits, 125 distinct
  graphs) generated with `src/generate_dataset.py`: noise parameters vary
  per circuit (5 simulated device profiles), and actual graph adjacency is
  saved per circuit (`qaoa_graphs_v2.csv`) to support GNN-based models.
  Simulation is done directly with a numpy statevector + Monte-Carlo noise
  trajectory method (no Qiskit dependency), validated by checking that
  simulated noise parameters correlate physically with resulting error size.
