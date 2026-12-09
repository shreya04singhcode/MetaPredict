
import os
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------
# 1. Load dataset
# ---------------------------------------

data = pd.read_csv(
    "outputs/reports/source_validation_dataset.csv"
)

features = [
    "Cement", "FA", "GGBS", "SF", "DG",
    "W/B", "Sand", "CA", "SP"
]

target = "CS"

os.makedirs("outputs/reports/source_balanced", exist_ok=True)

all_predictions = []
all_fold_metrics = []

# ---------------------------------------
# 2. Leave-one-reference-group-out
# ---------------------------------------

for age in [7, 28]:

    age_data = data[data["Curing age"] == age].copy()

    groups = sorted(age_data["validation_group"].unique())

    print(f"\nStarting {age}-day balanced validation")

    for held_out in groups:

        train = age_data[
            age_data["validation_group"] != held_out
        ].copy()

        test = age_data[
            age_data["validation_group"] == held_out
        ].copy()

        if len(train) == 0 or len(test) == 0:
            continue

        # ---------------------------------------
        # 3. Equal total weight per training group
        # ---------------------------------------

        group_counts = train.groupby(
            "validation_group"
        )["validation_group"].transform("size")

        sample_weights = 1.0 / group_counts

        # Normalize weights to mean 1
        sample_weights = (
            sample_weights / sample_weights.mean()
        )

        # ---------------------------------------
        # 4. Train Random Forest
        # ---------------------------------------

        model = RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=1
        )

        model.fit(
            train[features],
            train[target],
            sample_weight=sample_weights
        )

        # ---------------------------------------
        # 5. Predict held-out source
        # ---------------------------------------

        predictions = model.predict(test[features])

        result = test[
            [
                "Ref", "Source", "Nb", "Year",
                "Mixture_Code", "validation_group",
                "Curing age", "CS"
            ]
        ].copy()

        result["predicted_CS"] = predictions
        result["residual"] = (
            result["CS"] - result["predicted_CS"]
        )

        all_predictions.append(result)

        # ---------------------------------------
        # 6. Fold metrics
        # ---------------------------------------

        mae = mean_absolute_error(
            test[target], predictions
        )

        rmse = np.sqrt(
            mean_squared_error(test[target], predictions)
        )

        r2 = (
            r2_score(test[target], predictions)
            if len(test) >= 2 else np.nan
        )

        all_fold_metrics.append({
            "Curing age": age,
            "Held_out_group": held_out,
            "Test_records": len(test),
            "MAE_MPa": mae,
            "RMSE_MPa": rmse,
            "R2": r2
        })

        print(
            f"{held_out}: n={len(test)}, MAE={mae:.3f}"
        )

# ---------------------------------------
# 7. Save predictions and fold metrics
# ---------------------------------------

pred_df = pd.concat(
    all_predictions,
    ignore_index=True
)

fold_df = pd.DataFrame(all_fold_metrics)

pred_df.to_csv(
    "outputs/reports/source_balanced/"
    "balanced_predictions.csv",
    index=False
)

fold_df.to_csv(
    "outputs/reports/source_balanced/"
    "balanced_fold_metrics.csv",
    index=False
)

# ---------------------------------------
# 8. Overall pooled metrics
# ---------------------------------------

overall = []

for age in [7, 28]:

    subset = pred_df[
        pred_df["Curing age"] == age
    ]

    overall.append({
        "Curing age": age,
        "Records": len(subset),
        "Reference_groups": fold_df[
            fold_df["Curing age"] == age
        ]["Held_out_group"].nunique(),
        "MAE_MPa": mean_absolute_error(
            subset["CS"], subset["predicted_CS"]
        ),
        "RMSE_MPa": np.sqrt(
            mean_squared_error(
                subset["CS"], subset["predicted_CS"]
            )
        ),
        "R2": r2_score(
            subset["CS"], subset["predicted_CS"]
        )
    })

overall_df = pd.DataFrame(overall)

overall_df.to_csv(
    "outputs/reports/source_balanced/"
    "balanced_overall_metrics.csv",
    index=False
)

print("\nSOURCE-BALANCED VALIDATION COMPLETE")

print("\nOVERALL METRICS")
print(overall_df.round(4).to_string(index=False))

print("\nFILES SAVED IN:")
print("outputs/reports/source_balanced/")
