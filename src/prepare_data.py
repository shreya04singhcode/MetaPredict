from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "raw" / "Multi-source Modified Concrete Mechanical and Durability Dataset.xlsx"
OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SHEET = "Features_simple_data"

def load_source():
    df = pd.read_excel(INPUT, sheet_name=SHEET)
    # The first column is a sequential row number, not a physical material feature.
    if "Unnamed: 0" in df.columns:
        df = df.rename(columns={"Unnamed: 0": "record_id"})
    df.columns = [str(c).strip() for c in df.columns]
    return df

def prepare():
    df = load_source()

    required = [
        "Cement", "FA", "GGBS", "SF", "DG", "W/B",
        "Sand", "CA", "SP", "Curing age", "CS"
    ]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Required columns missing from workbook: {missing_cols}")

    # Convert expected numeric fields. Invalid strings become NaN and are reported.
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Preserve a raw copy; do not overwrite source values.
    df.to_csv(OUTPUT_DIR / "source_extracted.csv", index=False)

    # Target-specific modelling subset: only ages 7 and 28 days with measured CS.
    model = df[df["Curing age"].isin([7, 28])].copy()
    model = model[model["CS"].notna()].copy()

    # Physically impossible / invalid records are flagged for review, not silently removed.
    nonnegative_cols = ["Cement", "FA", "GGBS", "SF", "DG", "Sand", "CA", "SP"]
    model["invalid_nonpositive_age"] = model["Curing age"] <= 0
    model["invalid_wb_ratio"] = model["W/B"].isna() | (model["W/B"] <= 0)
    model["invalid_negative_component"] = (model[nonnegative_cols] < 0).any(axis=1)
    model["invalid_nonpositive_strength"] = model["CS"] <= 0
    model["review_flag"] = model[
        ["invalid_nonpositive_age", "invalid_wb_ratio",
         "invalid_negative_component", "invalid_nonpositive_strength"]
    ].any(axis=1)

    # Do not drop rows with missing input values here. The ML pipeline will impute
    # numeric input values using training-fold medians only.
    # Never impute the measured target (CS).
    model.to_csv(OUTPUT_DIR / "compressive_strength_7_28d.csv", index=False)

    # Data-quality summary
    summary = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "missing_count": [int(df[c].isna().sum()) for c in df.columns],
        "missing_percent": [round(float(df[c].isna().mean()*100), 2) for c in df.columns],
        "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    summary.to_csv(OUTPUT_DIR / "data_quality_summary.csv", index=False)

    age_summary = (
        df.assign(CS_valid=df["CS"].notna())
          .groupby("Curing age", dropna=False)
          .agg(total_rows=("CS", "size"), valid_CS=("CS_valid", "sum"))
          .reset_index()
    )
    age_summary.to_csv(OUTPUT_DIR / "strength_records_by_age.csv", index=False)

    print("Source rows:", len(df))
    print("Rows with measured CS at 7 or 28 days:", len(model))
    print(model.groupby("Curing age")["CS"].agg(["count", "min", "median", "mean", "max"]))
    print("Rows flagged for manual review:", int(model["review_flag"].sum()))
    print("Saved processed files to:", OUTPUT_DIR)

if __name__ == "__main__":
    prepare()
