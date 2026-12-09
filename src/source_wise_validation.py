
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. Project paths and model configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

WORKBOOK = (
    ROOT / "data" / "raw"
    / "Multi-source Modified Concrete Mechanical and Durability Dataset.xlsx"
)

OUT = ROOT / "outputs" / "reports"
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Cement", "FA", "GGBS", "SF", "DG",
    "W/B", "Sand", "CA", "SP", "Curing age"
]

TARGET = "CS"

MODEL_PARAMS = {
    "n_estimators": 300,
    "random_state": 42,
    "n_jobs": -1,
    "min_samples_leaf": 1
}


# --------------------------------------------------
# 2. Read original Origin dataset
# --------------------------------------------------

raw = pd.read_excel(
    WORKBOOK,
    sheet_name="Origin dataset",
    header=None
).iloc[5:].copy()

column_positions = {
    "Ref": 0,
    "Nb": 1,
    "Source": 2,
    "Year": 3,
    "Mixture_Code": 4,
    "Cement": 5,
    "FA": 7,
    "GGBS": 9,
    "SF": 11,
    "DG": 13,
    "W/B": 18,
    "Sand": 19,
    "CA": 21,
    "SP": 25,
    "Curing age": 28,
    "CS": 30
}

data = pd.DataFrame({
    name: raw.iloc[:, position].values
    for name, position in column_positions.items()
})

# Fill merged reference cells
data["Ref"] = (
    data["Ref"]
    .replace("", pd.NA)
    .astype("string")
    .str.strip()
    .replace("", pd.NA)
    .ffill()
)

# Convert model variables to numeric
for col in FEATURES + [TARGET]:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# Preserve original record metadata
data["Source"] = data["Source"].astype("string").str.strip()

# Keep only measured CS at 7 and 28 days
eligible = data[
    data[TARGET].notna()
    & data["Curing age"].isin([7, 28])
].copy()

print("\nORIGINAL DATA AUDIT")
print("Eligible records:", len(eligible))


# --------------------------------------------------
# 3. Create reference validation groups
# --------------------------------------------------

# References 21 and 24 have one shared
# mix-age-strength observation.
# Keep both original records but hold them
# out together during validation.

eligible["validation_group"] = eligible["Ref"]

eligible.loc[
    eligible["Ref"].isin(["[21]", "[24]"]),
    "validation_group"
] = "[21]+[24]"


# --------------------------------------------------
# 4. Identify incomplete model inputs
# --------------------------------------------------

missing_mask = eligible[FEATURES].isna().any(axis=1)

excluded = eligible[missing_mask].copy()
dataset = eligible[~missing_mask].copy()

excluded.to_csv(
    OUT / "source_validation_excluded_missing_inputs.csv",
    index=False
)

dataset.to_csv(
    OUT / "source_validation_dataset.csv",
    index=False
)

print("Records with missing inputs:", len(excluded))
print("Complete model records:", len(dataset))
print("Validation groups:", dataset["validation_group"].nunique())


# --------------------------------------------------
# 5. Leave-One-Reference-Group-Out validation
# --------------------------------------------------

all_predictions = []
fold_results = []
overall_results = []

for age in [7, 28]:

    age_data = dataset[
        dataset["Curing age"] == age
    ].copy()

    groups = sorted(age_data["validation_group"].unique())

    print(f"\nStarting {age}-day validation")
    print("Records:", len(age_data))
    print("Reference groups:", len(groups))

    for group in groups:

        train = age_data[
            age_data["validation_group"] != group
        ]

        test = age_data[
            age_data["validation_group"] == group
        ]

        if len(train) == 0 or len(test) == 0:
            continue

        model = RandomForestRegressor(**MODEL_PARAMS)

        model.fit(
            train[FEATURES],
            train[TARGET]
        )

        predictions = model.predict(test[FEATURES])

        result = test[
            ["Ref", "Source", "Nb", "Year",
             "Mixture_Code", "validation_group",
             "Curing age", "CS"]
        ].copy()

        result["predicted_CS"] = predictions
        result["residual"] = (
            result["CS"] - result["predicted_CS"]
        )

        all_predictions.append(result)

        mae = mean_absolute_error(
            test[TARGET], predictions
        )

        rmse = np.sqrt(
            mean_squared_error(test[TARGET], predictions)
        )

        r2 = (
            r2_score(test[TARGET], predictions)
            if len(test) >= 2
            and test[TARGET].nunique() > 1
            else np.nan
        )

        fold_results.append({
            "Curing age": age,
            "Held_out_group": group,
            "Train_records": len(train),
            "Test_records": len(test),
            "MAE_MPa": mae,
            "RMSE_MPa": rmse,
            "R2": r2
        })

        print(
            f"Group {group}: "
            f"test={len(test)}, MAE={mae:.3f}"
        )

    # Combine all out-of-source predictions
    age_predictions = [
        p for p in all_predictions
        if (p["Curing age"] == age).all()
    ]

    if age_predictions:
        pooled = pd.concat(age_predictions, ignore_index=True)

        actual = pooled["CS"]
        predicted = pooled["predicted_CS"]

        overall_results.append({
            "Curing age": age,
            "Records": len(pooled),
            "Reference_groups": len(groups),
            "MAE_MPa": mean_absolute_error(actual, predicted),
            "RMSE_MPa": np.sqrt(
                mean_squared_error(actual, predicted)
            ),
            "R2": (
                r2_score(actual, predicted)
                if actual.nunique() > 1
                else np.nan
            )
        })


# --------------------------------------------------
# 6. Save validation reports
# --------------------------------------------------

if not all_predictions:
    raise RuntimeError(
        "No predictions were generated. Check dataset and groups."
    )

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

fold_df = pd.DataFrame(fold_results)
overall_df = pd.DataFrame(overall_results)

predictions_df.to_csv(
    OUT / "source_wise_predictions.csv",
    index=False
)

fold_df.to_csv(
    OUT / "source_wise_fold_metrics.csv",
    index=False
)

overall_df.to_csv(
    OUT / "source_wise_overall_metrics.csv",
    index=False
)

# Age-wise summary of held-out group errors
group_summary = (
    fold_df.groupby("Curing age")
    .agg(
        Groups=("Held_out_group", "count"),
        Mean_group_MAE=("MAE_MPa", "mean"),
        Median_group_MAE=("MAE_MPa", "median"),
        Mean_group_RMSE=("RMSE_MPa", "mean")
    )
    .reset_index()
)

group_summary.to_csv(
    OUT / "source_wise_group_summary.csv",
    index=False
)


# --------------------------------------------------
# 7. Print final results
# --------------------------------------------------

print("\n" + "=" * 55)
print("SOURCE-WISE VALIDATION COMPLETED")
print("=" * 55)

print("\nOVERALL OUT-OF-SOURCE METRICS")
print(overall_df.to_string(index=False))

print("\nREFERENCE GROUP ERROR SUMMARY")
print(group_summary.to_string(index=False))

print("\nReports saved in:")
print(OUT)

