from pathlib import Path
import json
import hashlib
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "compressive_strength_7_28d.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "outputs" / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["Cement", "FA", "GGBS", "SF", "DG", "W/B",
            "Sand", "CA", "SP", "Curing age"]
TARGET = "CS"

def make_group_id(frame):
    # Group identical mix compositions across ages to reduce train/test leakage.
    mix_cols = ["Cement", "FA", "GGBS", "SF", "DG", "W/B",
                "Sand", "CA", "SP"]
    # Missing values are represented consistently in the group key.
    keys = frame[mix_cols].round(6).astype("string").fillna("<MISSING>")
    return keys.agg("|".join, axis=1).map(
        lambda x: hashlib.sha1(x.encode()).hexdigest()
    )

def main():
    df = pd.read_csv(DATA)
    df = df[df["review_flag"] == False].copy()
    df = df.dropna(subset=[TARGET])

    X = df[FEATURES]
    y = df[TARGET]
    groups = make_group_id(df)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("random_forest", RandomForestRegressor(
            n_estimators=400,
            min_samples_leaf=2,
            max_features=1.0,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    pred = model.predict(X.iloc[test_idx])

    metrics = {
        "model": "RandomForestRegressor",
        "target": TARGET,
        "features": FEATURES,
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "MAE_MPa": float(mean_absolute_error(y.iloc[test_idx], pred)),
        "RMSE_MPa": float(mean_squared_error(y.iloc[test_idx], pred) ** 0.5),
        "R2": float(r2_score(y.iloc[test_idx], pred)),
        "split": "GroupShuffleSplit by identical mix composition",
        "random_state": 42
    }

    joblib.dump(model, MODEL_DIR / "compressive_strength_rf.joblib")
    (MODEL_DIR / "model_metadata.json").write_text(json.dumps(metrics, indent=2))

    test_results = df.iloc[test_idx][["Curing age", TARGET]].copy()
    test_results["predicted_CS"] = pred
    test_results["residual"] = test_results[TARGET] - test_results["predicted_CS"]
    test_results.to_csv(REPORT_DIR / "heldout_predictions.csv", index=False)

    # Age-wise held-out metrics; report only if enough held-out observations exist.
    age_metrics = []
    for age in [7, 28]:
        mask = test_results["Curing age"] == age
        part = test_results.loc[mask]
        if len(part):
            age_metrics.append({
                "curing_age_days": age,
                "test_records": len(part),
                "MAE_MPa": mean_absolute_error(part[TARGET], part["predicted_CS"]),
                "RMSE_MPa": mean_squared_error(part[TARGET], part["predicted_CS"]) ** 0.5,
                "R2": r2_score(part[TARGET], part["predicted_CS"]) if len(part) >= 2 else None
            })
    pd.DataFrame(age_metrics).to_csv(REPORT_DIR / "age_wise_metrics.csv", index=False)

    print(json.dumps(metrics, indent=2))
    print("Saved model and evaluation reports.")

if __name__ == "__main__":
    main()
