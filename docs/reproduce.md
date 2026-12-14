# Reproduce the benchmark

Run commands from the repository root. The scripts use relative paths. The saved reports can be read without installing Python.

## Setup

Tested on Linux with Python 3.12.16. Use a fresh environment. On Windows, activate with `.venv\Scripts\Activate.ps1` in PowerShell and set the thread variables individually with `$env:NAME="1"`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## Pick a starting point

| Goal | Command |
|---|---|
| Recompute topology counts, screening intervals, clipping and eight-qubit comparisons | `python src/paper_checks.py` |
| Check the depolarizing channel in Eq. (4) against Qiskit Aer | `python src/channel_check.py` |
| Check the saved experiment, including three Aer replays | `python src/verify.py` |
| Generate all classification plots and CSVs from saved predictions | `python src/classify.py` |
| Explore a single circuit interactively | Open [QAOA_Aer.ipynb](../QAOA_Aer.ipynb) at the repository root |

The verifier uses Python assertions. Run it without optimization flags. It checks circuit alignment, topology groups, reconstructed angles, all shot counts, costs, regression errors, confusion matrices, classification rates and ROC AUC.

## Full regeneration

The following commands overwrite generated outputs. Keep the two input CSVs in [data/processed](../data/processed) unchanged. Results can vary slightly between numerical libraries.

```bash
python src/recover.py
python src/simulate.py
python src/evaluate.py
python src/figure.py
python src/classify.py
python src/verify.py
python src/paper_checks.py
python src/channel_check.py
```

| File | Purpose |
|---|---|
| [qaoa_graphs_v2.csv](../data/processed/qaoa_graphs_v2.csv) | Vertex counts and JSON edge lists by graph ID |
| [qaoa_mlqem_dataset_v2.csv](../data/processed/qaoa_mlqem_dataset_v2.csv) | Original circuit metadata and ideal values used to check reconstruction |
| [recover.py](../src/recover.py) | Replay the generator and write [angles.json](../data/aer/angles.json) in circuit ID order |
| [simulate.py](../src/simulate.py) | Build QAOA circuits and save [circuit measurements](../data/aer/circuits.csv) and [basis counts](../data/aer/counts.jsonl.gz) |
| [evaluate.py](../src/evaluate.py) | Fit the eight models, group graph topologies and write [regression outputs](../results/regression) |
| [figure.py](../src/figure.py) | Render the MAE comparison as PNG and PDF |
| [classify.py](../src/classify.py) | Use held-out estimates to calculate [classification results](../results/classification) and plots |
| [verify.py](../src/verify.py) | Check the saved outputs against their inputs |
| [requirements.txt](../requirements.txt) | Pin the scientific Python and Qiskit package versions |

The paper checks write [topology counts](../results/paper/topologies.csv) and [sensitivity results](../results/paper/sensitivity.csv). Depth errors and the eight-qubit comparison print to the console. Run without Python optimization so all assertions execute. The channel check prints the largest absolute matrix difference for each of six tests and fails above 10⁻¹².

## Earlier experiments

The [previous repository snapshot](https://github.com/SankarReddy23/Quantum-ml-qem/tree/4ba49b6719cdd338fa8ce1be312d83f2986970a8) preserves the earlier scripts, outputs and [original project](https://github.com/SankarReddy23/Quantum-ml-qem/tree/4ba49b6719cdd338fa8ce1be312d83f2986970a8/legacy). The original v1 experiment used a different target and synthesized higher noise levels from ideal labels. Use the current Aer measurements for the equal-shot comparison.
