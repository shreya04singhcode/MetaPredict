
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

FILE = ROOT / "data" / "raw" / (
    "Multi-source Modified Concrete Mechanical and Durability Dataset.xlsx"
)

OUT = ROOT / "outputs" / "reports"
OUT.mkdir(parents=True, exist_ok=True)

KEYS = [
    "Cement", "FA", "GGBS", "SF", "DG",
    "W/B", "Sand", "CA", "SP", "Curing age", "CS"
]

FEATURES = [
    "Cement", "FA", "GGBS", "SF", "DG",
    "W/B", "Sand", "CA", "SP", "Curing age"
]

# 1. Read feature dataset
features = pd.read_excel(
    FILE, sheet_name="Features_simple_data"
)

features = features.copy()
features.insert(0, "feature_row_id", range(1, len(features) + 1))

# 2. Read Origin dataset without disturbing its multi-row headers
origin_raw = pd.read_excel(
    FILE, sheet_name="Origin dataset", header=None
)

origin = origin_raw.iloc[5:].copy()

origin_columns = {
    0: "Ref",
    1: "Nb",
    2: "Source",
    3: "Year",
    4: "Mixture Code",
    5: "Cement",
    7: "FA",
    9: "GGBS",
    11: "SF",
    13: "DG",
    18: "W/B",
    19: "Sand",
    21: "CA",
    25: "SP",
    28: "Curing age",
    30: "CS",
}

origin = origin.rename(columns=origin_columns)

# 3. Standardize matching keys
for col in KEYS:
    features[col] = pd.to_numeric(
        features[col], errors="coerce"
    ).round(6)

    origin[col] = pd.to_numeric(
        origin[col], errors="coerce"
    ).round(6)

origin["Source"] = origin["Source"].astype("string").str.strip()

# 4. Build a source list for every unique composite key
source_map = (
    origin.groupby(KEYS, dropna=False)
    .agg(
        source_list=(
            "Source",
            lambda x: " | ".join(sorted(set(x.dropna())))
        ),
        source_count=("Source", "nunique"),
        origin_record_count=("Source", "size"),
    )
    .reset_index()
)

# 5. Match feature records with source mapping
mapped = features.merge(
    source_map,
    on=KEYS,
    how="left",
    indicator=True
)

mapped["mapping_status"] = "matched"
mapped.loc[mapped["_merge"] == "left_only", "mapping_status"] = "unmatched"
mapped.loc[mapped["source_count"] > 1, "mapping_status"] = "ambiguous"

# 6. Identify the actual model-eligible records
eligible = mapped[
    mapped["CS"].notna()
    & mapped["Curing age"].isin([7, 28])
].copy()

# 7. Check whether eligible records have ambiguous sources
eligible_ambiguous = eligible[
    eligible["mapping_status"] == "ambiguous"
].copy()

eligible_unmatched = eligible[
    eligible["mapping_status"] == "unmatched"
].copy()

# 8. Save audit files
mapped.to_csv(
    OUT / "source_mapping_all_records.csv", index=False
)

eligible.to_csv(
    OUT / "source_mapping_eligible_CS_7_28d.csv", index=False
)

eligible_ambiguous.to_csv(
    OUT / "ambiguous_eligible_records.csv", index=False
)

eligible_unmatched.to_csv(
    OUT / "unmatched_eligible_records.csv", index=False
)

source_map[source_map["source_count"] > 1].to_csv(
    OUT / "ambiguous_composite_keys.csv", index=False
)

# 9. Generate summary
summary = pd.DataFrame({
    "Metric": [
        "Feature records",
        "Origin records",
        "Unique composite keys in Origin",
        "Matched feature records",
        "Unmatched feature records",
        "Ambiguous feature records",
        "Eligible measured-CS 7/28-day records",
        "Eligible ambiguous records",
        "Eligible unmatched records",
        "Eligible 7-day records",
        "Eligible 28-day records",
    ],
    "Count": [
        len(features),
        len(origin),
        len(source_map),
        (mapped["mapping_status"] == "matched").sum(),
        (mapped["mapping_status"] == "unmatched").sum(),
        (mapped["mapping_status"] == "ambiguous").sum(),
        len(eligible),
        len(eligible_ambiguous),
        len(eligible_unmatched),
        (eligible["Curing age"] == 7).sum(),
        (eligible["Curing age"] == 28).sum(),
    ]
})

summary.to_csv(OUT / "source_mapping_audit_summary.csv", index=False)

print("\nSOURCE MAPPING AUDIT COMPLETED")
print(summary.to_string(index=False))
print(f"\nReports saved in: {OUT}")
