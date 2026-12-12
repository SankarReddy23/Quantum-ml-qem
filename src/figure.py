import matplotlib.pyplot as plt
import pandas as pd

s = pd.read_csv("results/regression/scores.csv")
fig, ax = plt.subplots(figsize=(8, 5.2))
data = s.query("shots==6144").sort_values("MAE", ascending=False)
colors = [
    "#1f7063" if x in ["Readout", "ZNE"] else "#993e24" if x == "Raw" else "#285487"
    for x in data.model
]
ax.barh(data.model, data.MAE, color=colors, height=0.64)
for i, x in enumerate(data.MAE):
    ax.text(x + 0.002, i, f"{x:.4f}", va="center", fontsize=9)
ax.set_xlim(0, data.MAE.max() * 1.21)
ax.set_xlabel("Mean absolute error in expected cut size (lower is better)")
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
fig.suptitle("QAOA Max-Cut error at 6,144 simulated shots per circuit", fontsize=14)
ax.set_title(
    "1,500 circuits  /  93 graph topologies  /  grouped five-fold evaluation",
    fontsize=10,
)
fig.tight_layout()
for ext in ["pdf", "png"]:
    fig.savefig("results/regression/comparison." + ext, dpi=300)
