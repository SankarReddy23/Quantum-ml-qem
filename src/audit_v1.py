import pandas as pd
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from evaluate import models

d = pd.read_csv("data/raw/qaoa_mlqem_dataset_v1.csv")
X = d.drop(
    columns=["graph_id", "circuit_id", "ideal_expectation", "abs_error_unmitigated"]
).values
a, b = train_test_split(d.index, test_size=0.2, random_state=42)
y = d.ideal_expectation.values
pred = {"Raw": d.noisy_expectation.values[b]}
for key, m in models().items():
    pred[key] = m.fit(X[a], y[a]).predict(X[b])
pred["Average"] = (pred["SVR"] + pred["MLP"]) / 2
ss = StandardScaler().fit(X[a])
stack = StackingRegressor(
    [(k, models()[k][-1]) for k in ("SVR", "MLP")],
    final_estimator=LinearRegression(),
    cv=5,
)
pred["Stack"] = stack.fit(ss.transform(X[a]), y[a]).predict(ss.transform(X[b]))
print(
    "Negative labels",
    sum(y < 0),
    "Test IDs shared with train",
    d.graph_id.iloc[b].isin(d.graph_id.iloc[a]).sum(),
)
for k, v in pred.items():
    print(k, mean_absolute_error(y[b], v))
