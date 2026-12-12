"""Exploratory follow-up. Run after evaluate.py."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

d = pd.read_csv("data/aer/circuits.csv")
p = pd.read_csv("results/predictions.csv")
center = d.n_edges.to_numpy() / 2
y = d.ideal.to_numpy()
# Every ZZ term is attenuated by (1-2r)^2. Model the remaining gate attenuation.
signal = (d.budget6144.to_numpy() - center) / (1 - 2 * d.readout.to_numpy()) ** 2
load = d.n_cx * d.two_q / d.n_qubits
X = np.column_stack(
    [signal, signal * load, signal * load**2, signal * d.one_q * (1 + d.p)]
)
v = np.zeros(len(y))
for train, test in GroupKFold(5).split(X, groups=p.group):
    reg = LinearRegression(fit_intercept=False).fit(X[train], (y - center)[train])
    v[test] = center[test] + reg.predict(X[test])
err = abs(v - y)
print(
    "Exploratory centered linear regression",
    err.mean(),
    100 * (1 - err.mean() / abs(d.budget6144 - y).mean()),
)
p["Centered6144"] = v
p[["circuit_id", "fold", "Centered6144"]].to_csv(
    "results/extension_predictions.csv", index=False
)
for key in [
    "Raw6144",
    "ZNE6144",
    "Readout6144",
    "Stack6144",
    "SVR6144",
    "Centered6144",
]:
    d[key] = abs(p[key] - y)
print(
    d.groupby("n_qubits")[
        ["Raw6144", "ZNE6144", "Readout6144", "Stack6144", "SVR6144", "Centered6144"]
    ]
    .mean()
    .to_string()
)
