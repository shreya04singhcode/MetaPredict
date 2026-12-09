
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# Input files
data_path = "outputs/reports/source_validation_dataset.csv"
prediction_path = "outputs/reports/source_wise_predictions.csv"

# Load datasets
data = pd.read_csv(data_path)
predictions = pd.read_csv(prediction_path)

features = [
    "Cement", "FA", "GGBS", "SF", "DG",
    "W/B", "Sand", "CA", "SP"
]

# Match predictions with their original input features
keys = [
    "Ref", "Nb", "Curing age", "CS",
    "validation_group"
]

merged = predictions.merge(
    data[keys + features],
    on=keys,
    how="left",
    validate="one_to_one"
)

if merged[features].isna().any().any():
    raise ValueError("Some prediction records could not be matched.")

results = []

# Leave-one-validation-group-out nearest-neighbour analysis
for group in sorted(merged["validation_group"].unique()):

    test = merged[merged["validation_group"] == group].copy()

    train = data[
        data["validation_group"] != group
    ].copy()

    for age in [7, 28]:

        test_age = test[test["Curing age"] == age].copy()
        train_age = train[train["Curing age"] == age].copy()

        if len(test_age) == 0 or len(train_age) == 0:
            continue

        # Standardize using training data only
        scaler = StandardScaler()

        X_train = scaler.fit_transform(train_age[features])
        X_test = scaler.transform(test_age[features])

        # Find nearest training mixture
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
        nn.fit(X_train)

        distances, indices = nn.kneighbors(X_test)

        nearest = train_age.iloc[indices.flatten()].reset_index(drop=True)

        test_age = test_age.reset_index(drop=True)

        for i in range(len(test_age)):

            results.append({
                "Ref": test_age.loc[i, "Ref"],
                "Source": test_age.loc[i, "Source"],
                "Nb": test_age.loc[i, "Nb"],
                "validation_group": group,
                "Curing age": age,
                "Actual_CS": test_age.loc[i, "CS"],
                "Predicted_CS": test_age.loc[i, "predicted_CS"],
                "Absolute_Error": abs(test_age.loc[i, "residual"]),
                "Nearest_Ref": nearest.loc[i, "Ref"],
                "Nearest_Source": nearest.loc[i, "Source"],
                "Nearest_Nb": nearest.loc[i, "Nb"],
                "Nearest_Distance": distances[i][0]
            })

# Save record-level results
result_df = pd.DataFrame(results)

result_df.to_csv(
    "outputs/reports/nearest_neighbor_results.csv",
    index=False
)

# Summarize error against nearest-neighbour distance
result_df["Distance_Category"] = pd.cut(
    result_df["Nearest_Distance"],
    bins=[-np.inf, 1, 2, 3, np.inf],
    labels=["0-1", "1-2", "2-3", "Above 3"]
)

summary = result_df.groupby(
    ["Curing age", "Distance_Category"],
    observed=False
).agg(
    Records=("Absolute_Error", "size"),
    Mean_Distance=("Nearest_Distance", "mean"),
    Mean_Absolute_Error=("Absolute_Error", "mean"),
    Median_Absolute_Error=("Absolute_Error", "median")
).reset_index()

summary.to_csv(
    "outputs/reports/nearest_neighbor_summary.csv",
    index=False
)

print("\nNEAREST NEIGHBOR ANALYSIS COMPLETED")
print("\nRECORDS ANALYZED:", len(result_df))
print("\nDISTANCE VS ERROR SUMMARY")
print(summary.round(3).to_string(index=False))

print("\nFILES SAVED:")
print("outputs/reports/nearest_neighbor_results.csv")
print("outputs/reports/nearest_neighbor_summary.csv")

