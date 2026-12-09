
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path("outputs/reports")

FILES = {
    "Baseline_RF": BASE / "source_wise_predictions.csv",
    "Balanced_RF": BASE / "source_balanced" / "balanced_predictions.csv",
    "Extra_Trees": BASE / "extra_trees" / "extra_trees_predictions.csv",
    "Gradient_Boosting": BASE / "gradient_boosting" / "gradient_boosting_predictions.csv"
}

OUT = BASE / "source_model_stability"
OUT.mkdir(parents=True, exist_ok=True)

# Load predictions
data = {}

for name, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(path)

    data[name] = pd.read_csv(path)
    print(f"{name}: {len(data[name])} rows loaded")

# Baseline provides the verified source metadata
reference = data["Baseline_RF"].copy()

check_cols = ["Curing age", "validation_group", "CS"]

# Check row-by-row alignment before attaching metadata
for name, df in data.items():

    if len(df) != len(reference):
        raise ValueError(f"Row count mismatch: {name}")

    for col in check_cols:
        if not np.array_equal(
            reference[col].to_numpy(),
            df[col].to_numpy()
        ):
            raise ValueError(
                f"Row alignment failed: {name}, column {col}"
            )

    if df["predicted_CS"].isna().any():
        raise ValueError(f"Missing predictions in {name}")

print("\nAll four models passed row-alignment checks.")

# Build a long-format prediction table
all_predictions = []

metadata_cols = [
    "Ref", "Source", "Nb", "Year",
    "Mixture_Code", "validation_group",
    "Curing age", "CS"
]

for name, df in data.items():

    # Use each model's predictions, but verified metadata
    # comes from the baseline file.
    temp = reference[metadata_cols].copy()

    temp["Model"] = name
    temp["predicted_CS"] = df["predicted_CS"].to_numpy()
    temp["residual"] = (
        temp["CS"].to_numpy()
        - temp["predicted_CS"].to_numpy()
    )

    temp["absolute_error"] = temp["residual"].abs()

    all_predictions.append(temp)

combined = pd.concat(all_predictions, ignore_index=True)

combined.to_csv(
    OUT / "all_model_predictions_with_metadata.csv",
    index=False
)

# Source-wise model metrics
source_metrics = (
    combined
    .groupby(["Curing age", "validation_group", "Model"])
    .agg(
        Records=("CS", "size"),
        MAE_MPa=("absolute_error", "mean"),
        RMSE_MPa=(
            "residual",
            lambda x: np.sqrt(np.mean(np.square(x)))
        ),
        Mean_residual_MPa=("residual", "mean"),
        Median_absolute_error_MPa=("absolute_error", "median")
    )
    .reset_index()
)

source_metrics.to_csv(
    OUT / "source_wise_model_metrics.csv",
    index=False
)

# Best model for each reference group and age
best_indices = (
    source_metrics
    .groupby(["Curing age", "validation_group"])["MAE_MPa"]
    .idxmin()
)

best_models = source_metrics.loc[best_indices].copy()

best_models = best_models.sort_values(
    ["Curing age", "MAE_MPa"]
)

best_models.to_csv(
    OUT / "best_model_by_source.csv",
    index=False
)

# Overall pooled and macro-average metrics
overall_rows = []

for age in [7, 28]:

    for model in data.keys():

        subset = combined[
            (combined["Curing age"] == age)
            & (combined["Model"] == model)
        ]

        group_table = source_metrics[
            (source_metrics["Curing age"] == age)
            & (source_metrics["Model"] == model)
        ]

        overall_rows.append({
            "Curing age": age,
            "Model": model,
            "Records": len(subset),
            "Pooled_MAE_MPa": subset["absolute_error"].mean(),
            "Pooled_RMSE_MPa": np.sqrt(
                np.mean(np.square(subset["residual"]))
            ),
            "Macro_source_MAE_MPa": group_table["MAE_MPa"].mean(),
            "Macro_source_RMSE_MPa": group_table["RMSE_MPa"].mean(),
            "Mean_residual_MPa": subset["residual"].mean()
        })

overall = pd.DataFrame(overall_rows)

overall.to_csv(
    OUT / "overall_stability_summary.csv",
    index=False
)

# How often each model is best
win_counts = (
    best_models
    .groupby(["Curing age", "Model"])
    .size()
    .reset_index(name="Source_groups_won")
)

win_counts.to_csv(
    OUT / "model_source_win_counts.csv",
    index=False
)

print("\nOVERALL MODEL STABILITY")
print(overall.round(4).to_string(index=False))

print("\nBEST MODEL BY SOURCE")
print(
    best_models[
        ["Curing age", "validation_group", "Model",
         "Records", "MAE_MPa", "Mean_residual_MPa"]
    ].round(3).to_string(index=False)
)

print("\nSOURCE GROUP WINS")
print(win_counts.to_string(index=False))

print(f"\nAnalysis complete. Files saved in: {OUT}")

