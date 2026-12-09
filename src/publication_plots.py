
import os
import pandas as pd
import matplotlib.pyplot as plt

# Separate folder: original graphs remain unchanged
OUT = "outputs/graphs/publication"
os.makedirs(OUT, exist_ok=True)

pred = pd.read_csv(
    "outputs/reports/source_wise_predictions.csv"
)

nn = pd.read_csv(
    "outputs/reports/nearest_neighbor_results.csv"
)

fold = pd.read_csv(
    "outputs/reports/source_wise_fold_metrics.csv"
)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.titlesize": 15
})

# ---------------------------------------
# FIGURE 1: Distance vs absolute error
# ---------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, age in zip(axes, [7, 28]):
    subset = nn[nn["Curing age"] == age]

    ax.scatter(
        subset["Nearest_Distance"],
        subset["Absolute_Error"],
        alpha=0.55,
        s=24
    )

    ax.set_title(f"{age}-day concrete")
    ax.set_xlabel("Nearest training mixture distance")
    ax.set_ylabel("Absolute error (MPa)")
    ax.grid(alpha=0.25)

fig.suptitle("Nearest-neighbour distance vs prediction error")
fig.tight_layout()

fig.savefig(
    f"{OUT}/Figure_1_Distance_Error.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)


# ---------------------------------------
# FIGURE 2: Actual vs predicted strength
# ---------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, age in zip(axes, [7, 28]):
    subset = pred[pred["Curing age"] == age]

    ax.scatter(
        subset["CS"],
        subset["predicted_CS"],
        alpha=0.55,
        s=25
    )

    low = min(
        subset["CS"].min(),
        subset["predicted_CS"].min()
    )

    high = max(
        subset["CS"].max(),
        subset["predicted_CS"].max()
    )

    ax.plot(
        [low, high],
        [low, high],
        linestyle="--",
        linewidth=1.5,
        label="Ideal prediction"
    )

    ax.set_title(f"{age}-day concrete")
    ax.set_xlabel("Actual strength (MPa)")
    ax.set_ylabel("Predicted strength (MPa)")
    ax.legend()
    ax.grid(alpha=0.25)

fig.suptitle("Source-wise validation: actual vs predicted")
fig.tight_layout()

fig.savefig(
    f"{OUT}/Figure_2_Actual_Predicted.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)


# ---------------------------------------
# FIGURE 3: Source-wise MAE with sample n
# ---------------------------------------

source_map = (
    pred.groupby("validation_group")["Source"]
    .first()
    .to_dict()
)

fold["Source"] = fold["Held_out_group"].map(source_map)
fold["Source_Label"] = (
    fold["Held_out_group"]
    + " | "
    + fold["Source"].fillna("Unknown")
)

fig, axes = plt.subplots(1, 2, figsize=(19, 11))

for ax, age in zip(axes, [7, 28]):

    subset = (
        fold[fold["Curing age"] == age]
        .sort_values("MAE_MPa", ascending=True)
        .copy()
    )

    bars = ax.barh(
        subset["Source_Label"],
        subset["MAE_MPa"]
    )

    ax.set_title(f"{age}-day source-wise MAE")
    ax.set_xlabel("MAE (MPa)")
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(axis="y", labelsize=9)

    for bar, n in zip(bars, subset["Test_records"]):
        ax.text(
            bar.get_width() + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"n={n}",
            va="center",
            fontsize=8
        )

fig.suptitle("Leave-one-reference-group-out validation")
fig.tight_layout()

fig.savefig(
    f"{OUT}/Figure_3_Source_MAE.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)


# ---------------------------------------
# FIGURE 4: Residual distributions
# ---------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, age in zip(axes, [7, 28]):
    subset = pred[pred["Curing age"] == age]

    ax.hist(
        subset["residual"],
        bins=25,
        alpha=0.75,
        edgecolor="black"
    )

    ax.axvline(
        0,
        linestyle="--",
        linewidth=1.5,
        label="Zero residual"
    )

    ax.set_title(f"{age}-day concrete")
    ax.set_xlabel("Residual: actual - predicted (MPa)")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(alpha=0.2)

fig.suptitle("Source-wise validation: residual distribution")
fig.tight_layout()

fig.savefig(
    f"{OUT}/Figure_4_Residual_Distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close(fig)


print("\nPUBLICATION FIGURES GENERATED SUCCESSFULLY")

for filename in os.listdir(OUT):
    print(os.path.join(OUT, filename))
