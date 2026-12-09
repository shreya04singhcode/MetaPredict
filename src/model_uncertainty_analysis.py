
import pandas as pd
import numpy as np
import re
from pathlib import Path
from itertools import combinations

BASE_DIR = Path("outputs/reports")

MODEL_FILES = {
    "Baseline_RF": BASE_DIR / "source_wise_fold_metrics.csv",
    "Balanced_RF": BASE_DIR / "source_balanced" / "balanced_fold_metrics.csv",
    "Extra_Trees": BASE_DIR / "extra_trees" / "extra_trees_fold_metrics.csv",
    "Gradient_Boosting": BASE_DIR / "gradient_boosting" / "gradient_boosting_fold_metrics.csv"
}

OUTPUT_DIR = BASE_DIR / "uncertainty_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAP = 10000
RANDOM_STATE = 42


def normalize_group(value):
    numbers = re.findall(r"\d+", str(value))

    if not numbers:
        return str(value).strip()

    return "+".join(numbers)


# Load all model results
model_data = {}

for model_name, file_path in MODEL_FILES.items():

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    data = pd.read_csv(file_path)

    # Automatically identify the reference-group column
    if "validation_group" in data.columns:
        group_col = "validation_group"
    elif "Held_out_group" in data.columns:
        group_col = "Held_out_group"
    else:
        raise ValueError(
            f"No reference-group column found in {model_name}"
        )

    required = ["Curing age", group_col, "MAE_MPa"]

    if data[required].isna().any().any():
        raise ValueError(
            f"Missing values in required columns: {model_name}"
        )

    data["group_key"] = data[group_col].apply(normalize_group)

    data["MAE_MPa"] = pd.to_numeric(
        data["MAE_MPa"], errors="raise"
    )

    if data.duplicated(
        subset=["Curing age", "group_key"]
    ).any():
        raise ValueError(
            f"Duplicate age/reference combinations: {model_name}"
        )

    model_data[model_name] = data[
        ["Curing age", "group_key", "MAE_MPa"]
    ].copy()

    print(
        f"{model_name}: {len(data)} folds loaded "
        f"using column '{group_col}'"
    )


# Paired bootstrap analysis
rng = np.random.default_rng(RANDOM_STATE)

summary_results = []
group_results = []

model_pairs = list(combinations(MODEL_FILES.keys(), 2))

for age in [7, 28]:

    print(f"\nStarting {age}-day analysis")

    for model_a, model_b in model_pairs:

        a = model_data[model_a]
        b = model_data[model_b]

        a = a[a["Curing age"] == age]
        b = b[b["Curing age"] == age]

        paired = a.merge(
            b,
            on=["Curing age", "group_key"],
            suffixes=("_A", "_B"),
            how="inner"
        )

        unmatched_a = set(a["group_key"]) - set(b["group_key"])
        unmatched_b = set(b["group_key"]) - set(a["group_key"])

        if unmatched_a or unmatched_b:
            print(
                f"WARNING: Unmatched groups for "
                f"{model_a} vs {model_b}: "
                f"A={sorted(unmatched_a)}, "
                f"B={sorted(unmatched_b)}"
            )

        if len(paired) < 2:
            print("Insufficient matched groups. Skipping.")
            continue

        differences = (
            paired["MAE_MPa_A"].to_numpy()
            - paired["MAE_MPa_B"].to_numpy()
        )

        observed = differences.mean()
        n_groups = len(differences)

        bootstrap_means = np.empty(N_BOOTSTRAP)

        for i in range(N_BOOTSTRAP):

            sampled = rng.choice(
                differences,
                size=n_groups,
                replace=True
            )

            bootstrap_means[i] = sampled.mean()

        lower, upper = np.percentile(
            bootstrap_means,
            [2.5, 97.5]
        )

        probability_a_better = np.mean(
            bootstrap_means < 0
        )

        summary_results.append({
            "Curing age": age,
            "Model_A": model_a,
            "Model_B": model_b,
            "Matched_groups": n_groups,
            "Mean_MAE_difference_A_minus_B": observed,
            "CI_95_lower": lower,
            "CI_95_upper": upper,
            "Bootstrap_probability_A_better": probability_a_better
        })

        for _, row in paired.iterrows():

            group_results.append({
                "Curing age": age,
                "Model_A": model_a,
                "Model_B": model_b,
                "Reference_group": row["group_key"],
                "MAE_A": row["MAE_MPa_A"],
                "MAE_B": row["MAE_MPa_B"],
                "MAE_difference_A_minus_B":
                    row["MAE_MPa_A"] - row["MAE_MPa_B"]
            })

        print(
            f"{model_a} vs {model_b}: "
            f"groups={n_groups}, "
            f"difference={observed:.3f}, "
            f"95% CI=({lower:.3f}, {upper:.3f})"
        )


# Save results
summary_df = pd.DataFrame(summary_results)
group_df = pd.DataFrame(group_results)

summary_df.to_csv(
    OUTPUT_DIR / "paired_bootstrap_summary.csv",
    index=False
)

group_df.to_csv(
    OUTPUT_DIR / "paired_group_differences.csv",
    index=False
)

print("\nUNCERTAINTY ANALYSIS COMPLETE")
print(summary_df.round(4).to_string(index=False))
print(f"\nSaved results in: {OUTPUT_DIR}")
