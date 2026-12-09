
import json
import joblib
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "outputs/reports/source_validation_dataset.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "outputs/reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Cement", "FA", "GGBS", "SF", "DG",
    "W/B", "Sand", "CA", "SP"
]

TARGET = "CS"

MODEL_CONFIG = {
    7: ExtraTreesRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=1
    ),
    28: RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        min_samples_leaf=1
    )
}

df = pd.read_csv(DATA_PATH)
results = []

for age, model in MODEL_CONFIG.items():

    data = df[df["Curing age"] == age].copy()

    X = data[FEATURES]
    y = data[TARGET]

    model.fit(X, y)

    predictions = model.predict(X)

    joblib.dump(
        model,
        MODEL_DIR / f"metapredict_{age}day.joblib"
    )

    metrics = {
        "curing_age": age,
        "model": type(model).__name__,
        "training_records": len(data),
        "features": FEATURES,
        "training_MAE": mean_absolute_error(y, predictions),
        "training_RMSE": mean_squared_error(y, predictions) ** 0.5,
        "training_R2": r2_score(y, predictions)
    }

    results.append(metrics)

    print(f"\n{age}-DAY MODEL SAVED")
    print(json.dumps(metrics, indent=2))

with open(
    MODEL_DIR / "model_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(results, file, indent=4)

pd.DataFrame(results).to_csv(
    REPORT_DIR / "final_model_training_summary.csv",
    index=False
)

print("\nFINAL TRAINING COMPLETED.")
print("Models saved inside:", MODEL_DIR)
