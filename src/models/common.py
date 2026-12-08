"""
Shared utilities for the model_*.py scripts in this folder.
Keeping the split logic here (rather than copy-pasted in every file) means
every model is trained/evaluated on the EXACT same train/test split, so
results are fairly comparable when you run the files one by one.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "qaoa_mlqem_dataset_v1.csv")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "results", "results.csv")

FEATURE_COLS = [
    "p_qaoa_depth", "n_qubits", "n_edges",
    "n_cx", "n_sx", "n_x", "n_rz", "n_h",
    "circuit_depth", "two_qubit_depth",
    "sx_error", "x_error", "cx_error", "readout_error",
    "noisy_expectation",
]
TARGET_COL = "ideal_expectation"


def load_split():
    """Returns X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, noisy_test"""
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values
    noisy = df["noisy_expectation"].values

    X_train, X_test, y_train, y_test, noisy_train, noisy_test = train_test_split(
        X, y, noisy, test_size=0.2, random_state=RANDOM_STATE
    )
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train, X_test, X_train_s, X_test_s, y_train, y_test, noisy_test


def evaluate(name, y_test, y_pred, noisy_test, save=True):
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    baseline_mae = mean_absolute_error(y_test, noisy_test)
    improvement = 100 * (baseline_mae - mae) / baseline_mae

    print(f"\n[{name}]")
    print(f"  MAE  = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")
    print(f"  R2   = {r2:.4f}")
    print(f"  Improvement over unmitigated baseline: {improvement:+.1f}%")

    if save:
        save_result(name, mae, rmse, r2, improvement)

    return {"model": name, "MAE": mae, "RMSE": rmse, "R2": r2, "improvement_pct": improvement}


def save_result(name, mae, rmse, r2, improvement):
    """Append this model's result to results/results.csv, creating it if needed,
    and replacing any previous row for the same model name (so re-running a
    file updates its row instead of duplicating it)."""
    row = pd.DataFrame([{
        "model": name, "MAE": mae, "RMSE": rmse, "R2": r2, "improvement_pct": improvement
    }])
    if os.path.exists(RESULTS_PATH):
        existing = pd.read_csv(RESULTS_PATH)
        existing = existing[existing["model"] != name]
        combined = pd.concat([existing, row], ignore_index=True)
    else:
        combined = row
    combined = combined.sort_values("MAE")
    combined.to_csv(RESULTS_PATH, index=False)
    print(f"  -> saved to {os.path.abspath(RESULTS_PATH)}")
