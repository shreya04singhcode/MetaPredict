
import os
import pandas as pd
import numpy as np

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = pd.read_csv(
    "outputs/reports/source_validation_dataset.csv"
)

features = [
    "Cement", "FA", "GGBS", "SF", "DG",
    "W/B", "Sand", "CA", "SP"
]

output = "outputs/reports/extra_trees"
os.makedirs(output, exist_ok=True)

all_predictions = []
all_metrics = []

for age in [7, 28]:

    age_data = data[data["Curing age"] == age].copy()

    groups = sorted(age_data["validation_group"].unique())

    print(f"\nStarting {age}-day Extra Trees validation")

    for group in groups:

        train = age_data[
            age_data["validation_group"] != group
        ]

        test = age_data[
            age_data["validation_group"] == group
        ]

        if len(train) == 0 or len(test) == 0:
            continue

        model = ExtraTreesRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=1
        )

        model.fit(train[features], train["CS"])

        predictions = model.predict(test[features])

        result = test[
            [
                "Ref", "Source", "Nb", "Year",
                "Mixture_Code", "validation_group",
                "Curing age", "CS"
            ]
        ].copy()

        result["predicted_CS"] = predictions
        result["residual"] = result["CS"] - predictions

        all_predictions.append(result)

        mae = mean_absolute_error(test["CS"], predictions)
        rmse = np.sqrt(mean_squared_error(test["CS"], predictions))
        r2 = r2_score(test["CS"], predictions) if len(test) >= 2 else np.nan

        all_metrics.append({
            "Curing age": age,
            "Held_out_group": group,
            "Test_records": len(test),
            "MAE_MPa": mae,
            "RMSE_MPa": rmse,
            "R2": r2
        })

        print(f"{group}: n={len(test)}, MAE={mae:.3f}")

pred_df = pd.concat(all_predictions, ignore_index=True)
metrics_df = pd.DataFrame(all_metrics)

pred_df.to_csv(
    f"{output}/extra_trees_predictions.csv",
    index=False
)

metrics_df.to_csv(
    f"{output}/extra_trees_fold_metrics.csv",
    index=False
)

overall = []

for age in [7, 28]:

    subset = pred_df[pred_df["Curing age"] == age]

    overall.append({
        "Curing age": age,
        "Records": len(subset),
        "MAE_MPa": mean_absolute_error(subset["CS"], subset["predicted_CS"]),
        "RMSE_MPa": np.sqrt(mean_squared_error(subset["CS"], subset["predicted_CS"])),
        "R2": r2_score(subset["CS"], subset["predicted_CS"])
    })

overall_df = pd.DataFrame(overall)

overall_df.to_csv(
    f"{output}/extra_trees_overall_metrics.csv",
    index=False
)

print("\nEXTRA TREES VALIDATION COMPLETE")
print(overall_df.round(4).to_string(index=False))
