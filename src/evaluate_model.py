
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Project folders
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "outputs" / "reports"
GRAPHS = ROOT / "outputs" / "graphs"

REPORTS.mkdir(parents=True, exist_ok=True)
GRAPHS.mkdir(parents=True, exist_ok=True)

# Load held-out predictions
file_path = REPORTS / "heldout_predictions.csv"
df = pd.read_csv(file_path)

# Check required columns
required = ["Curing age", "CS", "predicted_CS", "residual"]
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# Calculate absolute error
df["absolute_error"] = df["residual"].abs()

# 1. Actual vs Predicted
plt.figure(figsize=(8, 6))

for age in sorted(df["Curing age"].unique()):
    subset = df[df["Curing age"] == age]
    plt.scatter(
        subset["CS"],
        subset["predicted_CS"],
        alpha=0.65,
        label=f"{int(age)} days"
    )

low = min(df["CS"].min(), df["predicted_CS"].min())
high = max(df["CS"].max(), df["predicted_CS"].max())

plt.plot([low, high], [low, high], "k--", label="Perfect prediction")
plt.xlabel("Actual compressive strength (MPa)")
plt.ylabel("Predicted compressive strength (MPa)")
plt.title("Actual vs Predicted Compressive Strength")
plt.legend()
plt.tight_layout()
plt.savefig(GRAPHS / "07_actual_vs_predicted.png", dpi=300)
plt.close()

# 2. Residual plot
plt.figure(figsize=(8, 6))

for age in sorted(df["Curing age"].unique()):
    subset = df[df["Curing age"] == age]
    plt.scatter(
        subset["predicted_CS"],
        subset["residual"],
        alpha=0.65,
        label=f"{int(age)} days"
    )

plt.axhline(0, color="black", linestyle="--")
plt.xlabel("Predicted compressive strength (MPa)")
plt.ylabel("Residual (MPa)")
plt.title("Residual Plot")
plt.legend()
plt.tight_layout()
plt.savefig(GRAPHS / "08_residual_plot.png", dpi=300)
plt.close()

# 3. Residual distribution
plt.figure(figsize=(8, 6))
plt.hist(df["residual"], bins=25, edgecolor="black")
plt.axvline(0, color="red", linestyle="--")
plt.xlabel("Residual (MPa)")
plt.ylabel("Frequency")
plt.title("Residual Distribution")
plt.tight_layout()
plt.savefig(GRAPHS / "09_residual_distribution.png", dpi=300)
plt.close()

# 4. Age-wise error summary
summary = df.groupby("Curing age").agg(
    test_records=("CS", "count"),
    MAE_MPa=("absolute_error", "mean"),
    Mean_residual=("residual", "mean"),
    Maximum_absolute_error=("absolute_error", "max")
).reset_index()

summary.to_csv(REPORTS / "detailed_error_summary.csv", index=False)

print("\nDETAILED ERROR SUMMARY")
print(summary.round(3).to_string(index=False))

print("\nGenerated graphs:")
print("07_actual_vs_predicted.png")
print("08_residual_plot.png")
print("09_residual_distribution.png")

print("\nEvaluation completed successfully.")
