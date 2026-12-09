
import os
import pandas as pd
import matplotlib.pyplot as plt

# Create output folder
os.makedirs("outputs/graphs", exist_ok=True)

# Load analysis files
pred = pd.read_csv(
    "outputs/reports/source_wise_predictions.csv"
)

nn = pd.read_csv(
    "outputs/reports/nearest_neighbor_results.csv"
)

fold = pd.read_csv(
    "outputs/reports/source_wise_fold_metrics.csv"
)

# -----------------------------------------
# PLOT A: Nearest distance vs absolute error
# -----------------------------------------

plt.figure(figsize=(9, 6))

for age in [7, 28]:
    subset = nn[nn["Curing age"] == age]

    plt.scatter(
        subset["Nearest_Distance"],
        subset["Absolute_Error"],
        alpha=0.65,
        label=f"{age}-day"
    )

plt.xlabel("Nearest Training Mixture Distance")
plt.ylabel("Absolute Prediction Error (MPa)")
plt.title("Nearest-Neighbour Distance vs Prediction Error")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    "outputs/graphs/10_distance_vs_error.png",
    dpi=300
)
plt.close()


# -----------------------------------------
# PLOT B: Actual vs predicted strength
# -----------------------------------------

plt.figure(figsize=(8, 7))

for age in [7, 28]:
    subset = pred[pred["Curing age"] == age]

    plt.scatter(
        subset["CS"],
        subset["predicted_CS"],
        alpha=0.55,
        label=f"{age}-day"
    )

minimum = min(pred["CS"].min(), pred["predicted_CS"].min())
maximum = max(pred["CS"].max(), pred["predicted_CS"].max())

plt.plot(
    [minimum, maximum],
    [minimum, maximum],
    linestyle="--",
    label="Ideal prediction"
)

plt.xlabel("Actual Compressive Strength (MPa)")
plt.ylabel("Predicted Compressive Strength (MPa)")
plt.title("Source-wise Validation: Actual vs Predicted")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    "outputs/graphs/11_source_actual_vs_predicted.png",
    dpi=300
)
plt.close()


# -----------------------------------------
# PLOT C: Source-wise MAE
# -----------------------------------------

source_map = (
    pred.groupby("validation_group")["Source"]
    .first()
    .to_dict()
)

fold["Source"] = fold["Held_out_group"].map(source_map)
fold["Source_Label"] = (
    fold["Held_out_group"] + " | " + fold["Source"].fillna("Unknown")
)

fig, axes = plt.subplots(1, 2, figsize=(16, 9))

for ax, age in zip(axes, [7, 28]):

    subset = (
        fold[fold["Curing age"] == age]
        .sort_values("MAE_MPa", ascending=True)
    )

    ax.barh(
        subset["Source_Label"],
        subset["MAE_MPa"]
    )

    ax.set_title(f"{age}-Day Source-wise MAE")
    ax.set_xlabel("MAE (MPa)")
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(axis="y", labelsize=8)

plt.suptitle("Leave-One-Reference-Group-Out Validation")
plt.tight_layout()

plt.savefig(
    "outputs/graphs/12_source_wise_MAE.png",
    dpi=300
)
plt.close()


# -----------------------------------------
# PLOT D: Residual distribution
# -----------------------------------------

plt.figure(figsize=(9, 6))

for age in [7, 28]:
    subset = pred[pred["Curing age"] == age]

    plt.hist(
        subset["residual"],
        bins=25,
        alpha=0.55,
        label=f"{age}-day"
    )

plt.axvline(
    0,
    linestyle="--",
    label="Zero residual"
)

plt.xlabel("Residual (Actual - Predicted) (MPa)")
plt.ylabel("Frequency")
plt.title("Source-wise Validation: Residual Distribution")
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    "outputs/graphs/13_source_residual_distribution.png",
    dpi=300
)
plt.close()


print("\nALL FOUR DIAGNOSTIC PLOTS GENERATED SUCCESSFULLY")

print("\nSaved files:")
print("10_distance_vs_error.png")
print("11_source_actual_vs_predicted.png")
print("12_source_wise_MAE.png")
print("13_source_residual_distribution.png")
