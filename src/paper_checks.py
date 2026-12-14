"""Paired topology bootstrap, clipping checks and independent metric verification.
Run with Python 3.12 and the repository requirements.
"""

from pathlib import Path
import json
from itertools import combinations

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score

root = Path(__file__).resolve().parents[1]
d = pd.read_csv(root / "data/aer/circuits.csv")
p = pd.read_csv(root / "results/regression/predictions.csv")
scores = pd.read_csv(root / "results/classification/metrics.csv").query("shots == 6144")
assert len(d) == len(p) == 1500 and d.circuit_id.equals(p.circuit_id)
assert d.graph_id.equals(p.graph_id) and np.allclose(d.ideal, p.ideal)
assert p.groupby("group").fold.nunique().max() == 1 and p.group.nunique() == 93
assert len(scores) == scores.model.nunique() == 11
out = root / "results/paper"
out.mkdir(parents=True, exist_ok=True)
graphs = {}
groups = p[["graph_id", "group", "fold"]].drop_duplicates()
assert len(groups) == groups.graph_id.nunique() == 125
groups = groups.set_index("graph_id")
for row in pd.read_csv(root / "data/processed/qaoa_graphs_v2.csv").itertuples():
    graph = nx.Graph()
    graph.add_nodes_from(range(row.n_qubits))
    graph.add_edges_from(json.loads(row.edges_json))
    graphs[row.graph_id] = graph
assert set(graphs) == set(groups.index)
for i, j in combinations(graphs, 2):
    same = groups.at[i, "group"] == groups.at[j, "group"]
    assert nx.is_isomorphic(graphs[i], graphs[j]) == same, (i, j)
groups["vertices"] = [len(graphs[i]) for i in groups.index]
counts = groups.groupby("vertices").agg(instances=("group", "size"), topologies=("group", "nunique"))
folds = groups.groupby(["vertices", "fold"]).group.nunique().unstack(fill_value=0)
assert counts.topologies.tolist() == [9, 11, 23, 25, 25]
assert folds.loc[8].tolist() == [7, 4, 5, 5, 4]
counts.join(folds.add_prefix("fold_")).to_csv(out / "topologies.csv")
m = d.n_edges.to_numpy()
y = p.ideal.to_numpy()
positive = y / m > 0.5
assert positive.sum() == 572


def weights(mask):
    _, g = np.unique(p.group[mask], return_inverse=True)
    k = g.max() + 1
    samples = np.random.default_rng(2026).integers(k, size=(5000, k))
    counts = np.array([np.bincount(i, minlength=k) for i in samples])
    return counts, g


all_rows = np.ones(len(p), dtype=bool)
w, g = weights(all_rows)


def total(values):
    return w @ np.bincount(g, weights=values)


def rates(label):
    return np.stack(
        [
            total(label == positive) / total(all_rows),
            2 * total(label & positive) / (total(label) + total(positive)),
        ],
        axis=1,
    )


raw = p.Raw6144.to_numpy()
raw_label = np.round(raw / m, 12) > 0.5
reference = rates(raw_label)
rows = []
for r in scores.itertuples():
    pred = p[r.model + "6144"].to_numpy()
    z = np.round(pred / m, 12)
    label = z > 0.5
    err = abs(pred - y)
    clipped = np.clip(pred, 0, m)
    a = roc_auc_score(positive, z)
    assert np.allclose(
        [a, err.mean(), (label == positive).mean(), f1_score(positive, label)],
        [r.AUC, r.MAE, r.accuracy, r.F1],
    )
    row = dict(
        model=r.model,
        MAE=err.mean(),
        outside=int((pred != clipped).sum()),
        clipped_MAE=abs(clipped - y).mean(),
        AUC=a,
        better=(err < abs(raw - y)).sum(),
        tied=(err == abs(raw - y)).sum(),
        worse=(err > abs(raw - y)).sum(),
    )
    delta = 100 * (reference - rates(label))
    for j, (name, baseline, estimate) in enumerate(
        [
            ("accuracy", (raw_label == positive).mean(), r.accuracy),
            ("F1", f1_score(positive, raw_label), r.F1),
        ]
    ):
        row[name + "_raw_minus_model_pp"] = 100 * (baseline - estimate)
        row[name + "_low_pp"], row[name + "_high_pp"] = np.quantile(
            delta[:, j], [0.025, 0.975]
        )
    rows.append(row)
result = pd.DataFrame(rows)
result.to_csv(out / "sensitivity.csv", index=False)
print(result.round(6).to_string(index=False))
print(
    "Ranking preserved",
    result.sort_values("MAE").model.tolist()
    == result.sort_values("clipped_MAE").model.tolist(),
)
print(
    "Minimum absolute SVR vs raw error gap", min(abs(abs(p.SVR6144 - y) - abs(raw - y)))
)
print("Depth MAE", abs(p.SVR6144 - y).groupby(d.p).mean())
mask = d.n_qubits == 8
w, g = weights(mask)
diff = (abs(p.SVR6144 - y) - abs(p.ZNE6144 - y))[mask]
print(
    "8-qubit groups",
    w.shape[1],
    "SVR minus ZNE",
    diff.mean(),
    np.quantile(total(diff) / total(np.ones(len(diff))), [0.025, 0.975]),
)
