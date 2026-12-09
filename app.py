import streamlit as st
import pandas as pd
import joblib
import altair as alt
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
REPORTS = ROOT / "outputs" / "reports"
FEATURES = ["Cement", "FA", "GGBS", "SF", "DG", "W/B", "Sand", "CA", "SP"]
DEFAULTS = {"Cement": 400.0, "FA": 0.0, "GGBS": 0.0, "SF": 0.0, "DG": 0.0, "W/B": 0.40, "Sand": 700.0, "CA": 1100.0, "SP": 5.0}
LABELS = {"Cement": "Cement (kg/m³)", "FA": "Fly Ash (FA) (kg/m³)", "GGBS": "GGBS (kg/m³)", "SF": "Silica Fume (SF) (kg/m³)", "DG": "Dolomite / Ground Additive (DG) (kg/m³)", "W/B": "Water-to-Binder Ratio", "Sand": "Fine Aggregate / Sand (kg/m³)", "CA": "Coarse Aggregate (kg/m³)", "SP": "Superplasticizer (SP) (kg/m³)"}
MODEL_INFO = {7: {"name": "Extra Trees Regressor", "mae": 8.357, "rmse": 10.121, "r2": 0.752}, 28: {"name": "Random Forest Regressor", "mae": 7.064, "rmse": 8.813, "r2": 0.749}}
METRIC_HELP = {
    "MAE": "Mean Absolute Error: average absolute difference between measured and predicted compressive strength. Lower is better. Unit: MPa.",
    "RMSE": "Root Mean Squared Error: square root of average squared prediction error. It penalises larger errors more strongly. Lower is better. Unit: MPa.",
    "R²": "Coefficient of determination: compares predictions with a mean-value baseline. Higher is generally better; it can be negative on held-out groups."
}

st.set_page_config(page_title="MetaPredict | AI Concrete Lab", page_icon="🧪", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp{background:var(--background-color);color:var(--text-color)}
.block-container{max-width:1450px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:var(--secondary-background-color)}
[data-testid="stMetric"]{background:var(--secondary-background-color);border:1px solid rgba(128,128,128,.18);border-radius:12px;padding:16px}
.mp-hero{padding:28px;border-radius:16px;margin-bottom:24px;background:var(--secondary-background-color);border:1px solid rgba(128,128,128,.2)}
.mp-eyebrow{color:#3985D6!important;font-size:12px;font-weight:700;letter-spacing:2px}
.mp-title{font-size:38px;font-weight:800;color:var(--text-color)!important;margin:5px 0}
.mp-subtitle{font-size:14px;opacity:.75;line-height:1.7}
.mp-result{padding:28px;border-radius:16px;background:var(--secondary-background-color);border:1px solid #3985D6;text-align:center}
.mp-result-value{font-size:50px;font-weight:800;color:#3985D6!important;margin:8px 0}
.mp-node{border-left:4px solid #3985D6;padding:13px 18px;margin:8px 0;background:var(--secondary-background-color);border-radius:0 10px 10px 0}
.mp-node-title{font-size:17px;font-weight:750}.mp-small{font-size:13px;opacity:.75}
.stButton button,.stFormSubmitButton button{border-radius:9px;font-weight:600;min-height:42px}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    return joblib.load(MODELS / "metapredict_7day.joblib"), joblib.load(MODELS / "metapredict_28day.joblib")

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

try:
    model_7, model_28 = load_models()
    data = load_csv(REPORTS / "source_validation_dataset.csv")
    predictions = load_csv(REPORTS / "source_wise_predictions.csv")
    fold_metrics = load_csv(REPORTS / "source_wise_fold_metrics.csv")
except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.info("Check that models/ and outputs/reports/ contain the required files.")
    st.stop()

pred_required = {"CS", "predicted_CS", "residual", "Curing age", "Source", "validation_group"}
fold_required = {"Curing age", "Held_out_group", "Train_records", "Test_records", "MAE_MPa", "RMSE_MPa", "R2"}
if not pred_required.issubset(predictions.columns) or not fold_required.issubset(fold_metrics.columns):
    st.error("Required columns are missing from the validation report files.")
    st.stop()
if not set(FEATURES + ["Curing age"]).issubset(data.columns):
    st.error("The model dataset is missing one or more required feature columns.")
    st.stop()

with st.sidebar:
    st.markdown("## 🧪 MetaPredict")
    st.caption("AI Concrete Research Platform")
    st.divider()
    page = st.radio("Select Section", ["Strength Predictor", "Model Performance", "Source-wise Performance", "Roadmap"], label_visibility="collapsed")
    st.divider()
    st.write("**Domain:** Modified Concrete")
    st.write("**Technology:** Python + Machine Learning")
    st.write("**Targets:** 7-Day / 28-Day CS")
    st.caption("Academic Research Prototype | 2026")

st.markdown('<div class="mp-hero"><div class="mp-eyebrow">AI-POWERED MATERIALS RESEARCH</div><div class="mp-title">MetaPredict</div><div class="mp-subtitle">Compressive Strength Prediction of SCM-Based Modified Concrete<br>An interactive machine-learning research platform for preliminary mix analysis.</div></div>', unsafe_allow_html=True)

# STRENGTH PREDICTOR
if page == "Strength Predictor":
    st.markdown("## Strength Predictor")
    st.caption("Enter mix proportions, curing age and slump. Material quantities are in kg/m³ unless stated otherwise.")
    age = st.radio("Select Curing Age", [7, 28], format_func=lambda x: f"{x} Days", horizontal=True)
    model = model_7 if age == 7 else model_28
    age_data = data[data["Curing age"] == age].copy()
    c1, c2 = st.columns(2)
    c1.metric("Selected ML Model", MODEL_INFO[age]["name"])
    c2.metric("Reference Dataset", f"{len(age_data)} records")
    st.divider()
    st.markdown("### Concrete Mix Composition")
    st.caption("Optional SCM components may be zero when absent. Required quantities and ratios must be positive.")
    with st.form("prediction_form"):
        columns = st.columns(3)
        values = {}
        for i, feature in enumerate(FEATURES):
            with columns[i % 3]:
                values[feature] = st.number_input(LABELS[feature], min_value=0.0, value=float(DEFAULTS[feature]), step=0.01 if feature == "W/B" else 1.0, format="%.3f" if feature == "W/B" else "%.2f", help="Zero is valid if this optional SCM is not used." if feature in ["FA", "GGBS", "SF", "DG"] else None)
        st.markdown("### Fresh Concrete Observation")
        slump = st.number_input("Slump Value (mm)", min_value=0.0, value=100.0, step=5.0, help="Record measured or target slump. It is not a feature in the currently trained ML models.")
        submitted = st.form_submit_button("🧠 Predict Compressive Strength", type="primary", width="stretch")
    if submitted:
        errors = [f"{LABELS[f]} must be greater than zero." for f in ["Cement", "W/B", "Sand", "CA", "SP"] if values[f] <= 0]
        if slump <= 0:
            errors.append("Slump must be greater than zero for this screening form.")
        if errors:
            st.error("Invalid Input — please correct the following:")
            for error in errors:
                st.write("• " + error)
            st.warning("Prediction was not generated. Review the mix proportions.")
        else:
            X = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
            prediction = float(model.predict(X)[0])
            if not pd.notna(prediction) or prediction <= 0:
                st.error("Invalid model output. Prediction is unavailable for these inputs.")
            else:
                st.markdown("### Prediction Output")
                st.markdown(f'<div class="mp-result"><div>PREDICTED COMPRESSIVE STRENGTH</div><div class="mp-result-value">{prediction:.2f}</div><div>MPa | {age}-Day Curing</div></div>', unsafe_allow_html=True)
                st.markdown("### Input Applicability Check")
                outside = []
                for feature in FEATURES:
                    low, high, entered = float(age_data[feature].min()), float(age_data[feature].max()), float(values[feature])
                    if entered < low or entered > high:
                        outside.append({"Feature": LABELS[feature], "Entered": entered, "Observed minimum": low, "Observed maximum": high})
                if outside:
                    st.warning("Outside Training Range / Review Required")
                    st.write("One or more values fall outside individual ranges observed in the age-specific dataset. Treat the estimate cautiously.")
                    st.dataframe(pd.DataFrame(outside), width="stretch", hide_index=True)
                else:
                    st.success("All nine ML inputs are within their individual observed training-data ranges.")
                st.caption("Individual range coverage does not guarantee that the complete mixture is represented in the dataset. This is not a confidence interval.")
                st.markdown("### Preliminary IS 10262 Design Considerations")
                st.info("This is a preliminary design-review checklist, not a complete IS 10262 mix-design calculation or compliance certificate.")
                st.write(f"**Slump entered:** {slump:.1f} mm")
                st.markdown("""
                - Confirm concrete grade and required target mean strength.
                - Review exposure condition and applicable durability limits, including water-binder ratio and minimum cementitious content.
                - Confirm nominal maximum aggregate size, aggregate grading and fine/coarse aggregate proportions.
                - Use actual specific gravity, moisture content and water absorption values for each material.
                - Verify cementitious material type and admixture compatibility/dosage.
                - Conduct trial mixes and laboratory tests; adjust proportions using measured workability and strength.
                """)
                st.warning("A complete IS 10262 design needs project-specific grade, exposure class, material properties, aggregate details and moisture corrections. This prototype does not collect all these inputs and cannot certify code compliance.")
                with st.expander("View complete input summary"):
                    summary = {LABELS[k]: v for k, v in values.items()}
                    summary["Slump (mm) — separate input"] = slump
                    st.dataframe(pd.DataFrame([summary]).T.rename(columns={0: "Entered value"}), width="stretch")
                st.caption("Slump is not passed to the ML model: existing models were trained on the nine listed features only.")
                st.success("Research estimate generated. Confirm the mix through laboratory trials and standard testing.")

# MODEL PERFORMANCE
elif page == "Model Performance":
    st.markdown("## Model Validation Performance")
    st.caption("Leave-One-Reference-Group-Out (LORO) validation results.")
    for age in [7, 28]:
        info = MODEL_INFO[age]
        st.markdown(f"### {age}-Day Prediction")
        st.write(f"Selected model: **{info['name']}**")
        a, b, c = st.columns(3)
        a.metric("MAE", f"{info['mae']:.3f} MPa", help=METRIC_HELP["MAE"])
        b.metric("RMSE", f"{info['rmse']:.3f} MPa", help=METRIC_HELP["RMSE"])
        c.metric("R²", f"{info['r2']:.3f}", help=METRIC_HELP["R²"])
        st.divider()
    st.info("These are source-wise validation metrics, not training-set fit metrics.")
    st.markdown("## Actual vs Predicted Compressive Strength")
    for age in [7, 28]:
        subset = predictions[predictions["Curing age"] == age].dropna(subset=["CS", "predicted_CS"]).copy()
        if subset.empty:
            st.warning(f"No validation records for {age} days.")
            continue
        st.markdown(f"### {age}-Day Results")
        a, b = st.columns(2)
        a.metric("Validation Records", len(subset))
        b.metric("Validation Groups", subset["validation_group"].nunique())
        low = float(min(subset["CS"].min(), subset["predicted_CS"].min()))
        high = float(max(subset["CS"].max(), subset["predicted_CS"].max()))
        points = alt.Chart(subset).mark_circle(size=65, opacity=0.65).encode(x=alt.X("CS:Q", title="Actual Compressive Strength (MPa)"), y=alt.Y("predicted_CS:Q", title="Predicted Compressive Strength (MPa)"), tooltip=["Source:N", "validation_group:N", alt.Tooltip("CS:Q", title="Actual", format=".2f"), alt.Tooltip("predicted_CS:Q", title="Predicted", format=".2f")])
        line_data = pd.DataFrame({"Actual": [low, high], "Predicted": [low, high]})
        ideal = alt.Chart(line_data).mark_line(color="#E07A3F", strokeDash=[7, 5], strokeWidth=2).encode(x="Actual:Q", y="Predicted:Q")
        st.altair_chart((points + ideal).properties(height=400).interactive(), width="stretch")
        st.caption("Dashed line represents ideal agreement.")
        st.divider()

# SOURCE-WISE PERFORMANCE
elif page == "Source-wise Performance":
    st.markdown("## Source-wise Model Performance")
    st.caption("Individual held-out reference groups under Leave-One-Reference-Group-Out validation.")
    with st.expander("Metric definitions and interpretation guide", expanded=True):
        st.markdown(f"- **MAE:** {METRIC_HELP['MAE']}\n- **RMSE:** {METRIC_HELP['RMSE']}\n- **R²:** {METRIC_HELP['R²']}")
        st.warning("IS 10262 does not prescribe universal MAE, RMSE or R² acceptance thresholds for ML validation. This guide is not a code standard.")
        st.markdown("""
        - **MAE / RMSE:** interpret relative to the dataset's strength range and mean strength. Smaller errors are preferable; there is no universal MPa cut-off.
        - **R² near 1:** better explanatory fit. **Near 0:** similar to predicting the group mean. **Negative:** worse than that baseline.
        - R² can be unstable for small held-out groups; always check test-record count and error metrics.
        """)
    age = st.radio("Select Curing Age", [7, 28], format_func=lambda x: f"{x} Days", horizontal=True, key="source_age")
    subset = fold_metrics[fold_metrics["Curing age"] == age].dropna(subset=["MAE_MPa", "RMSE_MPa", "R2"]).copy()
    if subset.empty:
        st.warning("No source-wise fold metrics available.")
    else:
        lookup = predictions[predictions["Curing age"] == age][["validation_group", "Source"]].drop_duplicates().groupby("validation_group")["Source"].first().to_dict()
        subset["Source"] = subset["Held_out_group"].map(lookup).fillna("Source name unavailable")
        subset = subset.sort_values("MAE_MPa")
        a, b, c = st.columns(3)
        a.metric("Reference Groups", len(subset))
        b.metric("Total Test Records", int(subset["Test_records"].sum()))
        c.metric("Mean Group MAE", f"{subset['MAE_MPa'].mean():.2f} MPa", help=METRIC_HELP["MAE"])
        for col, name, definition, unit in [("MAE_MPa", "MAE", METRIC_HELP["MAE"], "MPa"), ("RMSE_MPa", "RMSE", METRIC_HELP["RMSE"], "MPa"), ("R2", "R²", METRIC_HELP["R²"], "unitless")]:
            st.markdown(f"### Source-wise {name}")
            st.caption(definition)
            chart = alt.Chart(subset).mark_bar(cornerRadiusEnd=4).encode(x=alt.X(f"{col}:Q", title=f"{name} ({unit})"), y=alt.Y("Held_out_group:N", sort="-x", title="Held-out Reference Group"), tooltip=[alt.Tooltip("Source:N"), alt.Tooltip("Held_out_group:N"), alt.Tooltip("Test_records:Q"), alt.Tooltip(f"{col}:Q", title=name, format=".3f"), alt.Tooltip("Train_records:Q")]).properties(height=max(320, len(subset) * 23))
            st.altair_chart(chart, width="stretch")
        st.markdown("### Reference-wise Metrics Table")
        display_cols = ["Held_out_group", "Source", "Train_records", "Test_records", "MAE_MPa", "RMSE_MPa", "R2"]
        st.dataframe(subset[display_cols].round(3), width="stretch", hide_index=True)
        st.warning("Low error on one source does not guarantee similar performance on another. These are source-wise validation results, not independent laboratory replications.")

# ROADMAP
elif page == "Roadmap":
    st.markdown("## MetaPredict Development Roadmap")
    st.caption("Follow the downward path from Python setup to a deployed concrete-strength prediction app.")
    def node(number, title, description):
        st.markdown(f'<div class="mp-node"><div class="mp-node-title">{number}. {title}</div><div class="mp-small">{description}</div></div>', unsafe_allow_html=True)

    node("1", "Python", "Programming language for data preparation, model training and the app.")
    with st.expander("Step 1 — Python setup"):
        st.write("Install Python for Windows. Enable **Add Python to PATH** during installation. Verify in PowerShell:")
        st.code("python --version\npython -m pip --version", language="powershell")

    node("2", "VS Code", "Code editor used to organise and run the project.")
    with st.expander("Step 2 — VS Code setup"):
        st.write("Install VS Code and the Python extension. Open **File → Open Folder**, select your project, then open **Terminal → New Terminal**.")
        st.code("python -m venv .venv\n.venv\\Scripts\\Activate.ps1\npython -m pip install -r requirements.txt", language="powershell")

    node("3", "Data Collection (.csv)", "Collect published concrete mix records and arrange them in a structured CSV.")
    with st.expander("Step 3 — Exact CSV upload/import instructions in VS Code"):
        st.markdown("""
        **A. Put the CSV in your project**
        1. In VS Code Explorer, right-click the project folder → **New Folder**.
        2. Name it `data`; inside it create another folder named `raw`.
        3. Copy your `.csv` file into `data/raw/` using File Explorer, or drag it into `raw` in VS Code.
        4. Check the exact filename, e.g. `concrete_data.csv`.

        **B. Import it with Python**
        1. Create `read_data.py` in the project root.
        2. Paste the code below; edit the filename if yours is different.
        3. Save, then run `python read_data.py` in the VS Code terminal.
        """)
        st.code('''import pandas as pd

file_path = "data/raw/concrete_data.csv"
df = pd.read_csv(file_path)

print(df.head())
print(df.shape)
print(df.columns.tolist())''', language="python")
        st.write("`head()` previews rows; `shape` shows row and column counts; `columns` lists field names. If the file is not found, verify the folder and filename.")
        csv_upload = st.file_uploader("Optional: preview a CSV here (does not change trained models)", type=["csv"], key="roadmap_csv")
        if csv_upload is not None:
            try:
                preview = pd.read_csv(csv_upload)
                st.success(f"CSV loaded: {preview.shape[0]} rows × {preview.shape[1]} columns")
                st.dataframe(preview.head(10), width="stretch", hide_index=True)
            except Exception as error:
                st.error(f"Could not read CSV: {error}")

    node("4", "Data Cleaning", "Prepare consistent numeric data before model training.")
    with st.expander("Step 4 — Data cleaning in VS Code"):
        st.write("Inspect column names, data types, missing values and duplicates. Standardise units. Convert appropriate columns to numeric. Investigate missing values instead of silently filling them. Check invalid values and save a cleaned copy separately.")
        st.code('''import pandas as pd

df = pd.read_csv("data/raw/concrete_data.csv")
df.columns = df.columns.str.strip()
print(df.info())
print(df.isna().sum())
print(df.duplicated().sum())

# Create data/cleaned before saving
df.to_csv("data/cleaned/concrete_clean.csv", index=False)''', language="python")
        st.caption("Missing-value and duplicate treatment must follow the research protocol.")

    node("5", "Model Selection & Requirements", "Choose regression algorithms to learn mix-proportion relationships.")
    with st.expander("Step 5 — Decision Tree and Random Forest"):
        st.markdown("""
        **5.1 Decision Tree Regressor**  
        “Empty Tree Regressor” is not the usual algorithm name; the standard term is **Decision Tree Regressor**. It makes feature-based splits and predicts a numeric target. It is an interpretable baseline, but a single tree can overfit.

        **5.2 Random Forest Regressor**  
        Random Forest combines predictions from many decision trees. It can learn non-linear relationships and interactions and is generally more stable than a single tree.

        **Current MetaPredict features:** Cement, FA, GGBS, SF, DG, W/B, Sand, CA and SP.  
        **Target:** measured compressive strength (CS), with separate age-specific models. Slump is a separate UI/design input, not a trained feature.
        """)
        st.code("python -m pip install pandas numpy scikit-learn joblib", language="powershell")

    node("6", "Model Analysis", "Train, validate and compare algorithms using clean data.")
    with st.expander("Step 6.1 — Decision Tree analysis"):
        st.write("Separate X (nine model features) and y (measured CS); create a reproducible hold-out set; fit the regressor; predict test records; calculate MAE, RMSE and R²; compare training and test errors to check overfitting.")
        st.code('''from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

tree = DecisionTreeRegressor(random_state=42)
tree.fit(X_train, y_train)
pred = tree.predict(X_test)
print("MAE:", mean_absolute_error(y_test, pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
print("R2:", r2_score(y_test, pred))''', language="python")
    with st.expander("Step 6.2 — Random Forest analysis on clean data"):
        st.write("Use the same documented features and target; train Random Forest; predict held-out records; calculate metrics; compare with the Decision Tree baseline. For multi-source research, hold out complete reference groups where possible. Select and document models separately for each curing age.")
        st.code('''from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

forest = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
forest.fit(X_train, y_train)
pred = forest.predict(X_test)
print("MAE:", mean_absolute_error(y_test, pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, pred)))
print("R2:", r2_score(y_test, pred))''', language="python")

    node("7", "Deployment", "Save models, build the interface and publish the app.")
    with st.expander("Step 7 — Deployment steps"):
        st.markdown("**7.1 Save trained models**")
        st.code('''import joblib
joblib.dump(model_7, "models/metapredict_7day.joblib")
joblib.dump(model_28, "models/metapredict_28day.joblib")''', language="python")
        st.markdown("""
        **7.2 Build `app.py`:** load models, collect inputs, validate values and display predictions.  
        **7.3 Maintain `requirements.txt`:** list libraries required by the app.  
        **7.4 Test locally:** check model loading, valid/invalid inputs and charts.
        """)
        st.code("python -m streamlit run app.py", language="powershell")
        st.markdown("""
        **7.5 GitHub:** commit the app, model files, required reports and dependency file. Do not upload `.venv`, secrets or private data.  
        **7.6 Streamlit Community Cloud:** connect the repository, select `main`, and set `app.py` as the entry point.  
        **7.7 Verify deployment:** test the live URL and every page.
        """)

    node("8", "MetaPredict", "Deployed research app combines trained models with an interactive Streamlit interface.")
    st.write("Current selected models: Extra Trees Regressor for 7-day strength and Random Forest Regressor for 28-day strength. Validation uses held-out reference groups.")

    node("9", "Enter Input Values & Predict", "Select curing age, enter the nine model inputs and record Slump separately.")
    st.write("The app screens inputs against individual training-data ranges and displays preliminary design-review considerations. A prediction is not a substitute for laboratory trials or a complete IS 10262 mix design.")

st.divider()
st.markdown('<div style="text-align:center;opacity:.7"><b>MetaPredict</b><br>SCM-Based Modified Concrete Research Platform<br>Python | Streamlit | Machine Learning<br><br>Academic Research Prototype | 2026</div>', unsafe_allow_html=True)

