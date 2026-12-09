# MetaPredict Phase 1 – Dataset audit

## Selected source
Workbook: `Multi-source Modified Concrete Mechanical and Durability Dataset.xlsx`  
Sheet: `Features_simple_data`

## Observed structure
- 2,578 records
- 18 columns including a sequential row-index column (`Unnamed: 0`)
- Modelling inputs: Cement, FA, GGBS, SF, DG, W/B, Sand, CA, SP, Curing age
- Target: CS (compressive strength, MPa)
- Curing ages include 1, 3, 4, 7, 14, 28, 49, 56, 60, 70, 84, 90, 91, 100, 120, 180, 182, 270, 273, 360 and 365 days.

## Target availability
- 7-day records with measured CS: 252
- 28-day records with measured CS: 793
- Combined modelling records: 1,045

## Missing input values
- Sand: 141 missing in the full sheet
- CA: 141 missing in the full sheet
- SP: 72 missing in the full sheet
- CS: 826 missing in the full sheet

For the selected 7/28-day target records, 242/252 seven-day rows and 783/793 28-day rows have all model input fields present. The project pipeline imputes missing numeric inputs using a training-set median. Missing CS targets are not imputed.

## Initial baseline result
A first Random Forest run used a single 80/20 GroupShuffleSplit, grouping identical mix compositions across curing ages:
- Train records: 835
- Held-out records: 210
- Overall MAE: 4.73 MPa
- Overall RMSE: 6.51 MPa
- Overall R²: 0.806

Age-wise held-out metrics:
- 7 days (52 test records): MAE 5.47 MPa, RMSE 7.09 MPa, R² 0.704
- 28 days (158 test records): MAE 4.48 MPa, RMSE 6.31 MPa, R² 0.804

These are preliminary single-split results, not publication-grade validation. The simplified feature sheet does not expose source/reference IDs. Before reporting final model performance, source IDs should be reconstructed from the workbook's `Origin dataset` sheet and source-held-out validation should be considered. Also inspect test method, specimen geometry, units and provenance for cross-study compatibility.

## Cleaning decisions
1. Retain the original workbook unchanged.
2. Remove the sequential index from model features.
3. Use only measured CS records at 7 and 28 days for the first model.
4. Do not impute missing target values.
5. Impute missing input values inside the ML pipeline (training data only).
6. Flag physically invalid values and IQR outliers for review; do not automatically delete genuine experiments.
7. Group identical mix compositions when splitting train/test to reduce leakage between curing-age records.

## Scope limitation
The selected sheet does not provide a density target. Density prediction is deferred until measured density data are supplied. This project currently predicts compressive strength only.
