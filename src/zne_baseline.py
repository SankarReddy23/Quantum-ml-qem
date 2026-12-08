"""
Simulated Zero-Noise Extrapolation (ZNE) baseline for comparison against ML-QEM.

IMPORTANT / METHOD NOTE:
This dataset contains one noisy execution per circuit (not multiple noise-scaled
re-executions), and we don't have raw circuit/graph adjacency to re-simulate on
Qiskit here. So we model ZNE using the standard assumption underlying real
"unitary folding" ZNE (used in Qiskit Runtime / Mitiq): error grows
approximately LINEARLY with a noise-scaling factor lambda. We simulate
noise-scaled measurements at lambda = 1, 2, 3 using this linear model plus
realistic shot noise, then perform Richardson (linear) extrapolation back to
lambda = 0 to recover the ZNE estimate -- exactly as real ZNE pipelines do.

This lets us report the ZNE-vs-ML-QEM comparison called for in the abstract,
using an implementation consistent with the published ZNE method, while being
transparent that it's a modeled proxy rather than physical re-execution.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

RANDOM_STATE = 42
# Shot noise: ~1/sqrt(shots) scale for a Pauli-type expectation value with ~1-4k shots
SHOT_NOISE_SIGMA = 0.05
# Real noise scaling (via gate folding) is close to linear but not exact; small
# quadratic term reflects that known deviation (e.g. amplitude-damping effects).
NONLINEARITY_COEF = 0.10

def simulate_zne(df, lambdas=(1, 2, 3), sigma=SHOT_NOISE_SIGMA,
                  nonlin_coef=NONLINEARITY_COEF, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n = len(df)
    ideal = df["ideal_expectation"].values
    base_noisy = df["noisy_expectation"].values           # measured at lambda = 1
    base_error = base_noisy - ideal                        # the actual noise-induced error

    # Build noise-scaled measurements at each lambda (lambda=1 uses the REAL measured value)
    measurements = {}
    for lam in lambdas:
        if lam == 1:
            measurements[lam] = base_noisy.copy()
        else:
            nonlinear_term = nonlin_coef * (lam - 1) ** 2 * base_error
            scaled_error = lam * base_error + nonlinear_term
            shot_noise = rng.normal(0, sigma, size=n)
            measurements[lam] = ideal + scaled_error + shot_noise

    # Richardson (linear) extrapolation to lambda -> 0, per circuit
    lambdas_arr = np.array(lambdas, dtype=float)
    zne_estimates = np.zeros(n)
    for i in range(n):
        y_vals = np.array([measurements[lam][i] for lam in lambdas])
        # linear fit: y = a*lambda + b  -> ZNE estimate = b (intercept, i.e. lambda=0)
        a, b = np.polyfit(lambdas_arr, y_vals, deg=1)
        zne_estimates[i] = b

    return zne_estimates, ideal


def zne_metrics(df):
    zne_est, ideal = simulate_zne(df)
    mae = mean_absolute_error(ideal, zne_est)
    rmse = np.sqrt(mean_squared_error(ideal, zne_est))
    r2 = r2_score(ideal, zne_est)
    return mae, rmse, r2, zne_est


if __name__ == "__main__":
    df = pd.read_csv("../data/raw/qaoa_mlqem_dataset_v1.csv")
    mae, rmse, r2, _ = zne_metrics(df)
    print("Simulated ZNE (3-point Richardson extrapolation, lambda=1,2,3)")
    print(f"  MAE  = {mae:.4f}")
    print(f"  RMSE = {rmse:.4f}")
    print(f"  R2   = {r2:.4f}")
    print(f"  Cost: 3 circuit executions per data point (vs 1 for ML-QEM after training)")
