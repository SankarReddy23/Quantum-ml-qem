"""
ML-QEM for QAOA Circuits — Model Training & Evaluation Pipeline
==================================================================
Trains several regression models to predict the noise-free ("ideal")
expectation value of a QAOA Max-Cut circuit from noisy measurement +
circuit/device features, then compares each model's error to the
unmitigated baseline (using the raw noisy expectation value as-is).

Run models one at a time by calling run_single_model(name) or run
everything with run_all(). Results (MAE, RMSE, R2, improvement over
baseline) are printed after each model and saved to results.csv.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

RANDOM_STATE = 42
DATA_PATH = "../data/raw/qaoa_mlqem_dataset_v1.csv"

FEATURE_COLS = [
    "p_qaoa_depth", "n_qubits", "n_edges",
    "n_cx", "n_sx", "n_x", "n_rz", "n_h",
    "circuit_depth", "two_qubit_depth",
    "sx_error", "x_error", "cx_error", "readout_error",
    "noisy_expectation",   # the noisy signal itself is the key predictor
]
TARGET_COL = "ideal_expectation"


def load_data():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values
    noisy = df["noisy_expectation"].values  # for baseline comparison
    return df, X, y, noisy


def split_data(X, y, noisy, test_size=0.2):
    X_train, X_test, y_train, y_test, noisy_train, noisy_test = train_test_split(
        X, y, noisy, test_size=test_size, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    return X_train, X_test, X_train_s, X_test_s, y_train, y_test, noisy_test


# ---- Model registry: name -> (needs_scaling, constructor) -----------------
MODELS = {
    "Linear Regression": (True, lambda: LinearRegression()),
    "Random Forest": (False, lambda: RandomForestRegressor(
        n_estimators=300, max_depth=None, random_state=RANDOM_STATE, n_jobs=-1)),
    "MLP (Neural Net)": (True, lambda: MLPRegressor(
        hidden_layer_sizes=(64, 32), activation="relu", max_iter=3000,
        early_stopping=True, random_state=RANDOM_STATE)),
    "Gradient Boosting": (False, lambda: GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE)),
    "HistGradientBoosting (LightGBM-style)": (False, lambda: HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, random_state=RANDOM_STATE)),
    "SVR (RBF kernel)": (True, lambda: SVR(kernel="rbf", C=10, epsilon=0.05)),
}


def baseline_metrics(y_test, noisy_test):
    mae = mean_absolute_error(y_test, noisy_test)
    rmse = np.sqrt(mean_squared_error(y_test, noisy_test))
    r2 = r2_score(y_test, noisy_test)
    return mae, rmse, r2


def run_single_model(name, X_train, X_test, X_train_s, X_test_s, y_train, y_test, baseline_mae):
    needs_scaling, constructor = MODELS[name]
    model = constructor()
    Xtr = X_train_s if needs_scaling else X_train
    Xte = X_test_s if needs_scaling else X_test

    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    improvement = 100 * (baseline_mae - mae) / baseline_mae

    print(f"\n[{name}]")
    print(f"  MAE  = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")
    print(f"  R2   = {r2:.4f}")
    print(f"  Improvement over unmitigated baseline: {improvement:+.1f}%")

    return {"model": name, "MAE": mae, "RMSE": rmse, "R2": r2,
            "improvement_pct": improvement}, model


def run_all():
    df, X, y, noisy = load_data()
    X_train, X_test, X_train_s, X_test_s, y_train, y_test, noisy_test = split_data(X, y, noisy)

    b_mae, b_rmse, b_r2 = baseline_metrics(y_test, noisy_test)
    print("=" * 60)
    print("BASELINE (unmitigated noisy expectation value, no ML)")
    print(f"  MAE  = {b_mae:.4f}")
    print(f"  RMSE = {b_rmse:.4f}")
    print(f"  R2   = {b_r2:.4f}")
    print("=" * 60)

    results = [{"model": "Unmitigated Baseline", "MAE": b_mae, "RMSE": b_rmse,
                "R2": b_r2, "improvement_pct": 0.0}]
    fitted_models = {}

    for name in MODELS:
        res, model = run_single_model(
            name, X_train, X_test, X_train_s, X_test_s, y_train, y_test, b_mae
        )
        results.append(res)
        fitted_models[name] = model

    # Add simulated ZNE baseline for comparison
    from zne_baseline import zne_metrics
    zne_mae, zne_rmse, zne_r2, _ = zne_metrics(df)
    zne_improvement = 100 * (b_mae - zne_mae) / b_mae
    results.append({"model": "Simulated ZNE (3-point Richardson)", "MAE": zne_mae,
                     "RMSE": zne_rmse, "R2": zne_r2, "improvement_pct": zne_improvement})
    print(f"\n[Simulated ZNE (3-point Richardson)]  (cost: 3x circuit executions)")
    print(f"  MAE  = {zne_mae:.4f}")
    print(f"  RMSE = {zne_rmse:.4f}")
    print(f"  R2   = {zne_r2:.4f}")
    print(f"  Improvement over unmitigated baseline: {zne_improvement:+.1f}%")

    results_df = pd.DataFrame(results).sort_values("MAE")
    results_df.to_csv("../results/results.csv", index=False)
    print("\n" + "=" * 60)
    print("FINAL LEADERBOARD (sorted by MAE, lower is better)")
    print("=" * 60)
    print(results_df.to_string(index=False))

    return results_df, fitted_models


if __name__ == "__main__":
    run_all()
