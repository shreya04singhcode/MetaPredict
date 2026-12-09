# MetaPredict – Phase 1 starter project

## Research scope
SCM-based modified concrete. Primary task: age-conditioned prediction of measured compressive strength at 7 and 28 days using the `Features_simple_data` sheet in the supplied multi-source workbook.

## Important dataset facts
- Source sheet: `Features_simple_data`
- 2,578 records and 18 columns (including a sequential record index)
- `CS` is the compressive-strength target in MPa.
- Valid measured `CS` records: 252 at 7 days and 793 at 28 days.
- Input missingness exists in Sand, CA and SP. The training pipeline imputes input values using training data only.
- Missing targets are not imputed.
- Outliers are flagged for review, not automatically removed.
- Repeated mix designs are grouped for train/test splitting to reduce leakage across curing ages.

## Setup (Windows)
1. Install Python 3.10 or newer.
2. Open Command Prompt in this folder.
3. Create a virtual environment:
   `python -m venv .venv`
4. Activate it:
   `.venv\Scripts\activate`
5. Install packages:
   `pip install -r requirements.txt`

## Run Phase 1
Run these commands from the project root:

1. `python src/prepare_data.py`
2. `python src/eda.py`
3. `python src/train_model.py`

The first script creates extracted and target-filtered CSVs. The EDA script writes graphs and diagnostic reports. The training script saves a Random Forest pipeline and held-out evaluation metrics.

## Research cautions
- This workbook contains records from multiple sources and curing ages. Confirm source-level provenance and test-method compatibility before treating all records as one homogeneous population.
- The simplified feature sheet does not expose source/reference IDs. For publication-grade validation, reconstruct source IDs from the workbook's `Origin dataset` sheet and consider source-held-out validation.
- A random/grouped split by mix composition is an initial leakage safeguard, not a substitute for external validation.
- Do not interpret model predictions as IS/ASTM compliance or as a replacement for laboratory testing.
- Density is not a target in this selected workbook sheet; do not predict density until measured density data are obtained.
