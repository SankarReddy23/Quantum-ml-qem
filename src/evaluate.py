import json

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def graph_classes():
    reps = []
    labels = {}
    for row in pd.read_csv("data/processed/qaoa_graphs_v2.csv").itertuples():
        g = nx.Graph()
        g.add_nodes_from(range(row.n_qubits))
        g.add_edges_from(json.loads(row.edges_json))
        for j, h in enumerate(reps):
            if nx.is_isomorphic(g, h):
                break
        else:
            j = len(reps)
            reps.append(g)
        labels[row.graph_id] = j
    return labels


def models():
    return {
        "Linear": make_pipeline(StandardScaler(), LinearRegression()),
        "RF": RandomForestRegressor(n_estimators=300, random_state=42),
        "GB": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, random_state=42
        ),
        "HistGB": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, random_state=42
        ),
        "SVR": make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.05)),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                max_iter=3000,
                early_stopping=True,
                random_state=42,
            ),
        ),
    }


def predict(X, y, groups):
    pred = {}
    folds = np.zeros(len(y), int)
    for f, (tr, te) in enumerate(GroupKFold(5).split(X, y, groups)):
        assert not set(groups[tr]) & set(groups[te])
        folds[te] = f
        print("Fold", f, flush=True)
        for name, m in models().items():
            pred.setdefault(name, np.zeros(len(y)))[te] = m.fit(X[tr], y[tr]).predict(
                X[te]
            )
        Z = np.zeros((len(tr), 2))
        for a, b in GroupKFold(5).split(X[tr], groups=groups[tr]):
            for j, key in enumerate(["SVR", "MLP"]):
                Z[b, j] = models()[key].fit(X[tr[a]], y[tr[a]]).predict(X[tr[b]])
        test = np.column_stack([pred[k][te] for k in ("SVR", "MLP")])
        pred.setdefault("Stack", np.zeros(len(y)))[te] = (
            LinearRegression().fit(Z, y[tr]).predict(test)
        )
    pred["Average"] = (pred["MLP"] + pred["SVR"]) / 2
    return folds, pred


if __name__ == "__main__":
    d = pd.read_csv("data/aer/circuits.csv")
    groups = d.graph_id.map(graph_classes()).to_numpy()
    print("Classes", len(set(groups)), flush=True)
    y = d.ideal.to_numpy()
    cols = [
        "p",
        "n_qubits",
        "n_edges",
        "n_cx",
        "n_rx",
        "n_rz",
        "n_h",
        "depth",
        "cx_depth",
        "one_q",
        "two_q",
        "readout",
    ]
    predictions = d[["circuit_id", "graph_id", "ideal"]].copy()
    predictions["group"] = groups
    results = []
    for shots, col in [(2048, "scale1"), (6144, "budget6144")]:
        X = d[cols + [col]].to_numpy()
        folds, pred = predict(X, y, groups)
        predictions["fold"] = folds
        pred["Raw"] = d[col].values
        pred["Readout"] = (
            d.n_edges / 2 + (d[col] - d.n_edges / 2) / (1 - 2 * d.readout) ** 2
        ).values
        if shots == 6144:
            pred["ZNE"] = d.zne.values
        err = np.abs(pred["Raw"] - y)
        # Resample whole topology groups. Intervals condition on fitted predictions.
        rng = np.random.default_rng(2026)
        sizes = np.bincount(groups)
        idx = rng.integers(len(sizes), size=(5000, len(sizes)))
        for name, v in pred.items():
            predictions[name + str(shots)] = v
            e = abs(y - v)
            delta = np.bincount(groups, weights=err - e)[idx].sum(1) / sizes[idx].sum(1)
            lo, hi = np.quantile(delta, [0.025, 0.975])
            results.append(
                {
                    "shots": shots,
                    "model": name,
                    "MAE": e.mean(),
                    "RMSE": np.sqrt((e**2).mean()),
                    "R2": r2_score(y, v),
                    "gain_pct": 100 * (1 - e.mean() / err.mean()),
                    "MAE_saved": err.mean() - e.mean(),
                    "low": lo,
                    "high": hi,
                    "wins": (e < err).mean(),
                }
            )
    predictions.to_csv("results/regression/predictions.csv", index=False)
    scores = pd.DataFrame(results).sort_values(["shots", "MAE"])
    print(scores.round(5).to_string(index=False))
    scores.to_csv("results/regression/scores.csv", index=False)
