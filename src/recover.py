import numpy as np
import pandas as pd

d = pd.read_csv("data/processed/qaoa_mlqem_dataset_v2.csv")


def recover(count, rows):
    rng = np.random.default_rng(7)
    angles = []
    for i, row in enumerate(rows.itertuples()):
        if i % 12 == 0:
            rng.random()
        p = row.p_qaoa_depth
        g = rng.uniform(0.2, 1.6, p)
        b = rng.uniform(0.2, 1.2, p)
        profile = rng.integers(5)
        rates = np.array(
            [
                [0.0003, 0.008, 0.018],
                [0.00045, 0.012, 0.034],
                [0.0006, 0.018, 0.045],
                [0.0008, 0.025, 0.06],
                [0.0012, 0.035, 0.08],
            ]
        )[profile] * rng.uniform(0.85, 1.15, 3)
        if max(abs(rates - [row.sx_error, row.cx_error, row.readout_error])) > 1e-13:
            break
        angles.append((g, b))
        for rate in ([rates[1]] * (2 * row.n_edges) + [rates[0]] * row.n_qubits) * (
            p * count
        ):
            if rng.random() < rate:
                rng.integers(3)
    return angles


if __name__ == "__main__":
    import json

    angles = recover(120, d)
    assert len(angles) == len(d) == 1500
    with open("data/aer/angles.json", "w") as f:
        json.dump([[g.tolist(), b.tolist()] for g, b in angles], f)
