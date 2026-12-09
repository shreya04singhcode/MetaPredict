
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Paths
DATA_PATH = Path("outputs/reports/source_validation_dataset.csv")
OUTPUT_DIR = Path("outputs/reports/gradient_boosting")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)

FEATURES = [
    "Cement", "FA", "GGBS", "SF", "DG",
    "W/B", "Sand", "CA", "SP"
]
TARGET = "CS"

all_predictions = []
all_fold_metrics = []

for age in [7, 28]:

    print(f"\nStarting {age}-day Gradient Boosting validation")

    age_data = df[df["Curing age"] == age].copy()
    groups = sorted(age_data["validation_group"].unique())

    for group in groups:

        train = age_data[age_data["validation_group"] != group].copy()
        test = age_data[age_data["validation_group"] == group].copy()

        X_train = train[FEATURES]
        y_train = train[TARGET]

        X_test = test[FEATURES]
        y_test = test[TARGET]

        model = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))

        r2 = (
            r2_score(y_test, predictions)
            if len(y_test) >= 2
            else np.nan
        )

        print(
            f"[{group}]: n={len(test)}, "
            f"MAE={mae:.3f}"
        )

        fold = pd.DataFrame({
            "Curing age": age,
            "validation_group": group,
            "CS": y_test.values,
            "predicted_CS": predictions,
            "residual": y_test.values - predictions
        })

        all_predictions.append(fold)

        all_fold_metrics.append({
            "Curing age": age,
            "validation_group": group,
            "Records": len(test),
            "MAE_MPa": mae,
            "RMSE_MPa": rmse,
            "R2": r2
        })

# Combine results
predictions_df = pd.concat(all_predictions, ignore_index=True)
fold_metrics_df = pd.DataFrame(all_fold_metrics)

predictions_df.to_csv(
    OUTPUT_DIR / "gradient_boosting_predictions.csv",
    index=False
)

fold_metrics_df.to_csv(
    OUTPUT_DIR / "gradient_boosting_fold_metrics.csv",
    index=False
)

# Overall pooled metrics
overall_results = []

for age in [7, 28]:

    subset = predictions_df[
        predictions_df["Curing age"] == age
    ]

    actual = subset["CS"]
    predicted = subset["predicted_CS"]

    overall_results.append({
        "Curing age": age,
        "Records": len(subset),
        "MAE_MPa": mean_absolute_error(actual, predicted),
        "RMSE_MPa": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    })

overall_df = pd.DataFrame(overall_results)

overall_df.to_csv(
    OUTPUT_DIR / "gradient_boosting_overall_metrics.csv",
    index=False
)

print("\nGRADIENT BOOSTING VALIDATION COMPLETE")
print(overall_df.round(4).to_string(index=False))

