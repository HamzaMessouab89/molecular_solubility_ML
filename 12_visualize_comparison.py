import pandas as pd
import matplotlib.pyplot as plt
import os

# Load comparison results
df = pd.read_csv("results/model_comparison.csv")
print(df)

# Normalize metric names (R² -> R2)
df["Metric"] = df["Metric"].str.strip().str.upper().str.replace("²", "2")

metrics = ["MAE", "RMSE", "R2"]
splits = ["Random Split", "Scaffold Split"]

# Create three separate plots
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, metric in zip(axes, metrics):
    values = df.loc[df["Metric"] == metric, splits].values.flatten()

    ax.bar(splits, values, color=["#4C72B0", "#DD8452"])
    ax.set_title(metric)
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)

    for i, v in enumerate(values):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")

plt.suptitle("Random Split vs Scaffold Split")
plt.tight_layout()

# Save figure
os.makedirs("results", exist_ok=True)
plt.savefig("results/model_comparison.png", dpi=300)

plt.show()

print("Comparison plot saved successfully!")