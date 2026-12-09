from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "source_extracted.csv"
OUT = ROOT / "outputs" / "graphs"
REPORTS = ROOT / "outputs" / "reports"
OUT.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

sns.set_theme()

def main():
    df = pd.read_csv(DATA)
    numeric = df.select_dtypes(include="number")

    # 1. Missing-value percentage
    missing = (df.isna().mean() * 100).sort_values(ascending=False)
    missing.to_csv(REPORTS / "missing_value_percent.csv", header=["missing_percent"])
    plt.figure(figsize=(11, 6))
    missing[missing > 0].sort_values().plot(kind="barh")
    plt.xlabel("Missing values (%)")
    plt.title("Missing-value profile – Multi-source concrete dataset")
    plt.tight_layout()
    plt.savefig(OUT / "01_missing_values.png", dpi=180)
    plt.close()

    # 2. Compressive-strength distribution
    cs = df["CS"].dropna()
    plt.figure(figsize=(9, 5))
    plt.hist(cs, bins=30)
    plt.xlabel("Compressive strength (MPa)")
    plt.title("Distribution of measured compressive strength")
    plt.tight_layout()
    plt.savefig(OUT / "02_cs_distribution.png", dpi=180)
    plt.close()

    # 3. Number of valid CS observations by curing age
    age = df.groupby("Curing age")["CS"].count().sort_index()
    age.to_csv(REPORTS / "valid_strength_by_age.csv", header=["valid_CS_records"])
    plt.figure(figsize=(11, 5))
    age.plot(kind="bar")
    plt.ylabel("Number of measured records")
    plt.xlabel("Curing age (days)")
    plt.title("Measured compressive-strength records by curing age")
    plt.tight_layout()
    plt.savefig(OUT / "03_records_by_age.png", dpi=180)
    plt.close()

    # 4. Compare 7-day and 28-day strength distributions
    subset = df[df["Curing age"].isin([7, 28]) & df["CS"].notna()]
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=subset, x="Curing age", y="CS")
    plt.xlabel("Curing age (days)")
    plt.ylabel("Compressive strength (MPa)")
    plt.title("7-day vs 28-day measured compressive strength")
    plt.tight_layout()
    plt.savefig(OUT / "04_strength_by_target_age.png", dpi=180)
    plt.close()

    # 5. W/B ratio against compressive strength
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="W/B", y="CS", hue="Curing age",
                    palette="viridis", alpha=0.65, legend=False)
    plt.xlabel("Water-to-binder ratio")
    plt.ylabel("Compressive strength (MPa)")
    plt.title("W/B ratio vs compressive strength")
    plt.tight_layout()
    plt.savefig(OUT / "05_wb_vs_strength.png", dpi=180)
    plt.close()

    # 6. Correlation heatmap for numerical variables
    corr = numeric.corr()
    plt.figure(figsize=(13, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False)
    plt.title("Numerical feature correlation heatmap")
    plt.tight_layout()
    plt.savefig(OUT / "06_correlation_heatmap.png", dpi=180)
    plt.close()

    # 7. Distribution of input features
    inputs = ["Cement", "FA", "GGBS", "SF", "DG", "W/B",
              "Sand", "CA", "SP", "Curing age"]
    for col in inputs:
        plt.figure(figsize=(7, 4))
        plt.hist(df[col].dropna(), bins=30)
        plt.title(f"Distribution: {col}")
        plt.tight_layout()
        plt.savefig(OUT / f"distribution_{col.lower().replace('/', '_')}.png", dpi=160)
        plt.close()

    # 8. IQR outlier flags (diagnostic only; do not automatically delete)
    rows = []
    for col in inputs + ["CS"]:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5*iqr, q3 + 1.5*iqr
        count = int(((s < lower) | (s > upper)).sum())
        rows.append({"feature": col, "q1": q1, "q3": q3,
                     "iqr_lower_fence": lower, "iqr_upper_fence": upper,
                     "potential_outlier_count": count})
    pd.DataFrame(rows).to_csv(REPORTS / "iqr_outlier_flags.csv", index=False)

    print("EDA complete. Graphs:", OUT)
    print("Reports:", REPORTS)

if __name__ == "__main__":
    main()
