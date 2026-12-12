import gzip
import json

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score

from evaluate import graph_classes
from recover import d, recover
from simulate import graphs, simulate

c = pd.read_csv("data/aer/circuits.csv")
p = pd.read_csv("results/regression/predictions.csv")
s = pd.read_csv("results/regression/scores.csv")
assert len(c) == len(p) == 1500 and len(s) == 21
assert np.array_equal(c.circuit_id, np.arange(1500)) and np.array_equal(
    c.circuit_id, p.circuit_id
)
assert np.array_equal(c.graph_id.map(graph_classes()), p.group)
assert p.groupby("group").fold.nunique().max() == 1
print("Maximum ideal discrepancy", abs(c.ideal - d.ideal_expectation).max())
assert abs(c.ideal - d.ideal_expectation).max() < 1e-10
with open("data/aer/angles.json") as handle:
    angles = json.load(handle)
recovered = recover(120, d)
assert len(recovered) == 1500 and all(
    np.allclose(ab, angles[i], atol=1e-14, rtol=0) for i, ab in enumerate(recovered)
)
assert len(angles) == 1500
with gzip.open("data/aer/counts.jsonl.gz", "rt") as f:
    counts = list(map(json.loads, f))
assert len(counts) == len(c)
for i, row in enumerate(c.itertuples()):
    assert counts[i]["id"] == i
    raw = counts[i]["counts"]
    cost = [
        sum(
            ((z >> u) ^ (z >> v)) & 1
            for u, v in json.loads(graphs.loc[row.graph_id, "edges_json"])
        )
        for z in range(2**row.n_qubits)
    ]
    for k in "123":
        assert sum(raw[k]) == 2048 and np.isclose(
            np.dot(cost, raw[k]) / 2048, getattr(row, "scale" + k)
        )
    assert sum(raw["extra"]) == 4096 and np.isclose(
        (np.dot(cost, raw["extra"]) + 2048 * row.scale1) / 6144, row.budget6144
    )
    assert np.isclose(row.zne, (4 * row.scale1 + row.scale2 - 2 * row.scale3) / 3)
for row in s.itertuples():
    assert np.isclose(
        row.MAE, mean_absolute_error(c.ideal, p[row.model + str(row.shots)])
    )
for i in [0, 600, 1499]:
    out, raw = simulate(d.iloc[i], angles[i])
    assert raw == counts[i]["counts"]
print("Verified counts, folds, MAEs and three replayed circuits")
assert np.allclose(p.ideal, c.ideal)
assert np.allclose(p.Raw6144, c.budget6144)
assert np.allclose(p.Raw2048, c.scale1)
assert np.allclose(p.ZNE6144, c.zne)
for row in s.itertuples():
    error = p[row.model + str(row.shots)] - c.ideal
    raw_mae = abs(p["Raw" + str(row.shots)] - c.ideal).mean()
    assert np.isclose(row.RMSE, np.sqrt((error**2).mean()))
    assert np.isclose(row.gain_pct, 100 * (1 - row.MAE / raw_mae))

# Check classification independently against the held-out regression predictions.
metrics = pd.read_csv("results/classification/metrics.csv")
assert len(metrics) == len(s) and not metrics.duplicated(["shots", "model"]).any()
truth = c.ideal / c.n_edges > 0.5
assert truth.sum() == 572
for row in metrics.itertuples():
    score = (p[row.model + str(row.shots)] / c.n_edges).round(12)
    pred = score > 0.5
    tn, fp, fn, tp = [
        int((a & b).sum())
        for a, b in [(~truth, ~pred), (~truth, pred), (truth, ~pred), (truth, pred)]
    ]
    assert (tn, fp, fn, tp) == (row.TN, row.FP, row.FN, row.TP)
    expected = [
        (tn + tp) / len(c),
        tp / (tp + fp),
        tp / (tp + fn),
        2 * tp / (2 * tp + fp + fn),
        roc_auc_score(truth, score),
    ]
    np.testing.assert_allclose(
        expected, [row.accuracy, row.precision, row.recall, row.F1, row.AUC]
    )
print("Verified confusion matrices and classification metrics at both shot budgets.")
