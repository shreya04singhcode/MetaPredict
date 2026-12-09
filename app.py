
import streamlit as st
import pandas as pd
import joblib
import altair as alt

from pathlib import Path

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "outputs" / "reports"

DATA_PATH = REPORT_DIR / "source_validation_dataset.csv"
PREDICTION_PATH = REPORT_DIR / "source_wise_predictions.csv"
FOLD_PATH = REPORT_DIR / "source_wise_fold_metrics.csv"

FEATURES = [
    "Cement", "FA", "GGBS", "SF", "DG",
    "W/B", "Sand", "CA", "SP"
]

DEFAULT_VALUES = {
    "Cement": 400.0,
    "FA": 0.0,
    "GGBS": 0.0,
    "SF": 0.0,
    "DG": 0.0,
    "W/B": 0.40,
    "Sand": 700.0,
    "CA": 1100.0,
    "SP": 5.0
}

LABELS = {
    "Cement": "Cement",
    "FA": "Fly Ash (FA)",
    "GGBS": "GGBS",
    "SF": "Silica Fume (SF)",
    "DG": "Dolomite / Ground Additive (DG)",
    "W/B": "Water-to-Binder Ratio",
    "Sand": "Fine Aggregate (Sand)",
    "CA": "Coarse Aggregate (CA)",
    "SP": "Superplasticizer (SP)"
}

MODEL_INFO = {
    7: {
        "name": "Extra Trees Regressor",
        "mae": 8.357,
        "rmse": 10.121,
        "r2": 0.752
    },
    28: {
        "name": "Random Forest Regressor",
        "mae": 7.064,
        "rmse": 8.813,
        "r2": 0.749
    }
}

# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="MetaPredict | AI Concrete Lab",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 3. ADAPTIVE PROFESSIONAL CSS
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: var(--background-color);
    color: var(--text-color);
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4, h5, h6,
p, label, li,
[data-testid="stMarkdownContainer"] {
    color: var(--text-color);
}

[data-testid="stSidebar"] {
    background-color: var(--secondary-background-color);
    border-right: 1px solid rgba(128,128,128,0.18);
}

[data-testid="stMetric"] {
    background-color: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.18);
    border-radius: 12px;
    padding: 18px;
}

.stNumberInput input {
    border-radius: 8px;
    color: var(--text-color);
    background-color: var(--secondary-background-color);
}

.stButton button,
.stFormSubmitButton button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 44px;
}

.mp-hero {
    padding: 30px;
    border-radius: 16px;
    margin-bottom: 24px;
    background: var(--secondary-background-color);
    border: 1px solid rgba(128,128,128,0.2);
}

.mp-eyebrow {
    color: #3985D6 !important;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 10px;
}

.mp-title {
    font-size: 38px;
    font-weight: 800;
    color: var(--text-color) !important;
    margin: 0;
}

.mp-subtitle {
    font-size: 14px;
    color: var(--text-color) !important;
    opacity: 0.75;
    margin-top: 10px;
    line-height: 1.7;
}

.mp-result {
    padding: 30px;
    border-radius: 16px;
    background: var(--secondary-background-color);
    border: 1px solid #3985D6;
    text-align: center;
}

.mp-result-label {
    font-size: 13px;
    letter-spacing: 1.5px;
    color: var(--text-color) !important;
    opacity: 0.75;
}

.mp-result-value {
    font-size: 52px;
    font-weight: 800;
    color: #3985D6 !important;
    margin: 10px 0;
}

.mp-result-unit {
    font-size: 15px;
    color: var(--text-color) !important;
}

hr {
    opacity: 0.2;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. LOAD MODELS AND DATA
# =====================================================

@st.cache_resource
def load_models():

    model_7 = joblib.load(
        MODEL_DIR / "metapredict_7day.joblib"
    )

    model_28 = joblib.load(
        MODEL_DIR / "metapredict_28day.joblib"
    )

    return model_7, model_28


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_predictions():
    return pd.read_csv(PREDICTION_PATH)


@st.cache_data
def load_fold_metrics():
    return pd.read_csv(FOLD_PATH)


try:

    model_7, model_28 = load_models()
    data = load_data()
    predictions = load_predictions()
    fold_metrics = load_fold_metrics()

except Exception as error:

    st.error(f"Unable to load project files: {error}")
    st.stop()


# Validate required columns

prediction_columns = {
    "CS", "predicted_CS", "residual",
    "Curing age", "Source", "validation_group"
}

fold_columns = {
    "Curing age", "Held_out_group",
    "Train_records", "Test_records",
    "MAE_MPa", "RMSE_MPa", "R2"
}

if not prediction_columns.issubset(predictions.columns):
    st.error("Required columns are missing from source-wise predictions.")
    st.stop()

if not fold_columns.issubset(fold_metrics.columns):
    st.error("Required columns are missing from fold metrics.")
    st.stop()


# =====================================================
# 5. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("## 🧪 MetaPredict")
    st.caption("AI Concrete Research Platform")

    st.divider()

    st.markdown("### Navigation")

    page = st.radio(
        "Select Section",
        [
            "Strength Predictor",
            "Model Performance",
            "Feature Importance",
            "Residual Analysis",
            "Source-wise Performance",
            "Dataset Overview"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Project Details")

    st.write("**Domain:** Modified Concrete")
    st.write("**Technology:** Machine Learning")
    st.write("**Platform:** Python + Streamlit")
    st.write("**Targets:** 7-Day / 28-Day CS")

    st.divider()

    st.caption("Academic Research Prototype")


# =====================================================
# 6. HEADER
# =====================================================

st.markdown(
    '<div class="mp-hero">'
    '<div class="mp-eyebrow">AI-POWERED MATERIALS RESEARCH</div>'
    '<div class="mp-title">MetaPredict</div>'
    '<div class="mp-subtitle">'
    'Compressive Strength Prediction of SCM-Based Modified Concrete'
    '<br>An interactive machine learning platform for concrete mix analysis.'
    '</div></div>',
    unsafe_allow_html=True
)


# =====================================================
# 7. STRENGTH PREDICTOR
# =====================================================

if page == "Strength Predictor":

    st.markdown("## Strength Prediction")

    st.caption(
        "Enter concrete mix composition and select the curing age."
    )

    age = st.radio(
        "Select Curing Age",
        [7, 28],
        format_func=lambda x: f"{x} Days",
        horizontal=True
    )

    selected_model = model_7 if age == 7 else model_28
    info = MODEL_INFO[age]

    age_data = data[data["Curing age"] == age].copy()

    c1, c2 = st.columns(2)

    c1.metric("Selected ML Model", info["name"])
    c2.metric("Reference Dataset", f"{len(age_data)} Records")

    st.divider()

    st.markdown("### Concrete Mix Composition")

    st.caption(
        "Material quantities in kg/m³, except W/B ratio."
    )

    with st.form("prediction_form"):

        col1, col2, col3 = st.columns(3)
        inputs = {}

        for index, feature in enumerate(FEATURES):

            column = [col1, col2, col3][index % 3]

            with column:

                inputs[feature] = st.number_input(
                    LABELS[feature],
                    min_value=0.0,
                    value=DEFAULT_VALUES[feature],
                    step=0.01 if feature == "W/B" else 1.0,
                    format="%.3f" if feature == "W/B" else "%.2f"
                )

        submitted = st.form_submit_button(
            "🧠 Predict Compressive Strength",
            type="primary",
            width="stretch"
        )

    if submitted:

        if inputs["W/B"] <= 0:

            st.error("Water-to-binder ratio must be greater than zero.")

        else:

            input_df = pd.DataFrame([inputs], columns=FEATURES)

            prediction = float(selected_model.predict(input_df)[0])

            st.divider()
            st.markdown("### Prediction Output")

            st.markdown(
                f'<div class="mp-result">'
                f'<div class="mp-result-label">'
                f'PREDICTED COMPRESSIVE STRENGTH'
                f'</div>'
                f'<div class="mp-result-value">{prediction:.2f}</div>'
                f'<div class="mp-result-unit">MPa | {age}-Day Curing</div>'
                f'</div>',
                unsafe_allow_html=True
            )

            st.markdown("### Applicability Assessment")

            outside = []

            for feature in FEATURES:

                minimum = age_data[feature].min()
                maximum = age_data[feature].max()
                entered = inputs[feature]

                if entered < minimum or entered > maximum:

                    outside.append({
                        "Feature": feature,
                        "Entered Value": entered,
                        "Observed Minimum": minimum,
                        "Observed Maximum": maximum
                    })

            if outside:

                st.warning(
                    "Some inputs are outside individual observed feature ranges."
                )

                st.dataframe(
                    pd.DataFrame(outside),
                    width="stretch",
                    hide_index=True
                )

            else:

                st.success(
                    "All inputs are within individual observed feature ranges."
                )

            st.caption(
                "Individual feature-range coverage does not guarantee "
                "that the complete mixture is represented in the dataset. "
                "This is not a calibrated confidence estimate."
            )

            with st.expander("View Mix Composition Details"):

                composition = pd.DataFrame({
                    "Material": list(inputs.keys()),
                    "Input Value": list(inputs.values())
                })

                st.dataframe(
                    composition,
                    width="stretch",
                    hide_index=True
                )

            st.info(
                "This is an ML-based research estimate. "
                "Laboratory compressive-strength testing is required "
                "for experimental confirmation."
            )


# =====================================================
# 8. MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.markdown("## Model Validation Performance")

    st.caption(
        "Leave-One-Reference-Group-Out validation results."
    )

    for age in [7, 28]:

        info = MODEL_INFO[age]

        st.markdown(f"### {age}-Day Prediction")
        st.write(f"Selected Model: **{info['name']}**")

        c1, c2, c3 = st.columns(3)

        c1.metric("MAE", f"{info['mae']:.3f} MPa")
        c2.metric("RMSE", f"{info['rmse']:.3f} MPa")
        c3.metric("R²", f"{info['r2']:.3f}")

        st.divider()

    st.info(
        "These are source-wise validation metrics, "
        "not training-set performance metrics."
    )

    st.markdown("## Actual vs Predicted Strength")

    st.caption(
        "Out-of-source predictions from leave-one-reference-group-out validation."
    )

    for age in [7, 28]:

        subset = predictions[
            predictions["Curing age"] == age
        ].dropna(subset=["CS", "predicted_CS"]).copy()

        if subset.empty:
            st.warning(f"No validation records for {age} days.")
            continue

        st.markdown(f"### {age}-Day Results")

        c1, c2 = st.columns(2)

        c1.metric("Validation Records", len(subset))
        c2.metric(
            "Validation Groups",
            subset["validation_group"].nunique()
        )

        minimum = min(
            subset["CS"].min(),
            subset["predicted_CS"].min()
        )

        maximum = max(
            subset["CS"].max(),
            subset["predicted_CS"].max()
        )

        scatter = alt.Chart(subset).mark_circle(
            size=65,
            opacity=0.65
        ).encode(
            x=alt.X(
                "CS:Q",
                title="Actual Compressive Strength (MPa)"
            ),
            y=alt.Y(
                "predicted_CS:Q",
                title="Predicted Compressive Strength (MPa)"
            ),
            tooltip=[
                "Source:N",
                "validation_group:N",
                alt.Tooltip("CS:Q", title="Actual"),
                alt.Tooltip("predicted_CS:Q", title="Predicted")
            ]
        )

        ideal_data = pd.DataFrame({
            "Actual": [minimum, maximum],
            "Predicted": [minimum, maximum]
        })

        ideal_line = alt.Chart(ideal_data).mark_line(
            strokeDash=[7, 5],
            strokeWidth=2,
            color="#E07A3F"
        ).encode(
            x="Actual:Q",
            y="Predicted:Q"
        )

        st.altair_chart(
            (scatter + ideal_line).properties(height=400).interactive(),
            width="stretch"
        )

        st.caption(
            "Dashed line represents ideal agreement."
        )

        st.divider()


# =====================================================
# 9. FEATURE IMPORTANCE
# =====================================================

elif page == "Feature Importance":

    st.markdown("## Feature Importance Analysis")

    st.caption(
        "Relative importance extracted from the final trained models."
    )

    st.info(
        "Feature importance describes model-specific predictive "
        "contributions. It does not establish causation."
    )

    for age, model in [(7, model_7), (28, model_28)]:

        st.markdown(f"### {age}-Day Model")

        st.write(f"Model: **{MODEL_INFO[age]['name']}**")

        importance_values = model.feature_importances_

        if len(importance_values) != len(FEATURES):

            st.error("Feature count mismatch.")
            continue

        importance_df = pd.DataFrame({
            "Feature": FEATURES,
            "Importance": importance_values
        }).sort_values("Importance", ascending=False)

        importance_df["Importance (%)"] = (
            importance_df["Importance"] * 100
        )

        chart = alt.Chart(importance_df).mark_bar(
            cornerRadiusEnd=5
        ).encode(
            x=alt.X(
                "Importance:Q",
                title="Relative Feature Importance",
                axis=alt.Axis(format="%")
            ),
            y=alt.Y(
                "Feature:N",
                sort="-x",
                title="Input Feature"
            ),
            tooltip=[
                "Feature:N",
                alt.Tooltip("Importance (%):Q", format=".2f")
            ]
        ).properties(height=350)

        st.altair_chart(chart, width="stretch")

        st.dataframe(
            importance_df[["Feature", "Importance (%)"]].round(3),
            width="stretch",
            hide_index=True
        )

        st.divider()


# =====================================================
# 10. RESIDUAL ANALYSIS
# =====================================================

elif page == "Residual Analysis":

    st.markdown("## Residual Analysis")

    st.caption(
        "Analysis of out-of-source prediction errors "
        "using source-wise validation predictions."
    )

    age = st.radio(
        "Select Curing Age",
        [7, 28],
        format_func=lambda x: f"{x} Days",
        horizontal=True,
        key="residual_age"
    )

    subset = predictions[
        predictions["Curing age"] == age
    ].dropna(
        subset=["CS", "predicted_CS", "residual"]
    ).copy()

    if subset.empty:

        st.warning("No residual records available.")

    else:

        # Recalculate residual from actual and prediction
        subset["Residual"] = (
            subset["CS"] - subset["predicted_CS"]
        )

        subset["Absolute Error"] = subset["Residual"].abs()

        mae = subset["Absolute Error"].mean()
        rmse = (subset["Residual"] ** 2).mean() ** 0.5
        mean_residual = subset["Residual"].mean()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Records", len(subset))
        c2.metric("MAE", f"{mae:.2f} MPa")
        c3.metric("RMSE", f"{rmse:.2f} MPa")
        c4.metric("Mean Residual", f"{mean_residual:.2f} MPa")

        st.divider()

        # Residual distribution

        st.markdown("### 1. Residual Distribution")

        histogram = alt.Chart(subset).mark_bar(
            opacity=0.8
        ).encode(
            x=alt.X(
                "Residual:Q",
                bin=alt.Bin(maxbins=30),
                title="Residual (Actual - Predicted) (MPa)"
            ),
            y=alt.Y(
                "count():Q",
                title="Number of Records"
            ),
            tooltip=["count():Q"]
        ).properties(height=350)

        zero_line_data = pd.DataFrame({"Residual": [0]})

        zero_line = alt.Chart(zero_line_data).mark_rule(
            color="#E07A3F",
            strokeDash=[6, 4],
            strokeWidth=2
        ).encode(x="Residual:Q")

        st.altair_chart(
            histogram + zero_line,
            width="stretch"
        )

        st.caption(
            "Negative residuals indicate overprediction; "
            "positive residuals indicate underprediction."
        )

        st.divider()

        # Residual vs predicted

        st.markdown("### 2. Residual vs Predicted Strength")

        residual_scatter = alt.Chart(subset).mark_circle(
            size=55,
            opacity=0.6
        ).encode(
            x=alt.X(
                "predicted_CS:Q",
                title="Predicted Compressive Strength (MPa)"
            ),
            y=alt.Y(
                "Residual:Q",
                title="Residual (MPa)"
            ),
            tooltip=[
                "Source:N",
                "validation_group:N",
                alt.Tooltip("CS:Q", title="Actual"),
                alt.Tooltip("predicted_CS:Q", title="Predicted"),
                alt.Tooltip("Residual:Q", format=".2f")
            ]
        )

        rule = alt.Chart(
            pd.DataFrame({"zero": [0]})
        ).mark_rule(
            color="#E07A3F",
            strokeDash=[6, 4],
            strokeWidth=2
        ).encode(y="zero:Q")

        st.altair_chart(
            (residual_scatter + rule).properties(height=380).interactive(),
            width="stretch"
        )

        st.divider()

        # Residual summary by age

        st.markdown("### 3. Residual Summary")

        summary = pd.DataFrame({
            "Metric": [
                "Number of Records",
                "Mean Residual",
                "Mean Absolute Error",
                "Root Mean Squared Error",
                "Maximum Absolute Error"
            ],
            "Value": [
                len(subset),
                mean_residual,
                mae,
                rmse,
                subset["Absolute Error"].max()
            ]
        })

        st.dataframe(
            summary.round(3),
            width="stretch",
            hide_index=True
        )

        st.info(
            "Residual analysis is based on independent "
            "source-wise validation predictions. It is not "
            "based on training-set predictions."
        )


# =====================================================
# 11. SOURCE-WISE PERFORMANCE
# =====================================================

elif page == "Source-wise Performance":

    st.markdown("## Source-wise Model Performance")

    st.caption(
        "Performance for individual held-out reference groups "
        "under leave-one-reference-group-out validation."
    )

    age = st.radio(
        "Select Curing Age",
        [7, 28],
        format_func=lambda x: f"{x} Days",
        horizontal=True,
        key="source_age"
    )

    subset = fold_metrics[
        fold_metrics["Curing age"] == age
    ].copy()

    subset = subset.dropna(
        subset=["MAE_MPa", "RMSE_MPa", "R2"]
    )

    if subset.empty:

        st.warning("No source-wise fold metrics available.")

    else:

        # Add source names from prediction metadata
        source_lookup = (
            predictions[
                predictions["Curing age"] == age
            ][["validation_group", "Source"]]
            .drop_duplicates()
            .groupby("validation_group")["Source"]
            .first()
            .to_dict()
        )

        subset["Source"] = subset["Held_out_group"].map(
            source_lookup
        ).fillna("Source name unavailable")

        subset = subset.sort_values(
            "MAE_MPa",
            ascending=True
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Reference Groups", len(subset))

        c2.metric("Total Test Records", int(subset["Test_records"].sum()))

        c3.metric(
            "Mean Group MAE",
            f"{subset['MAE_MPa'].mean():.2f} MPa"
        )

        st.divider()

        # Source-wise MAE chart

        st.markdown("### 1. Source-wise MAE")

        mae_chart = alt.Chart(subset).mark_bar(
            cornerRadiusEnd=4
        ).encode(
            x=alt.X(
                "MAE_MPa:Q",
                title="MAE (MPa)"
            ),
            y=alt.Y(
                "Held_out_group:N",
                sort="-x",
                title="Held-out Reference Group"
            ),
            tooltip=[
                "Source:N",
                "Held_out_group:N",
                "Test_records:Q",
                alt.Tooltip("MAE_MPa:Q", format=".3f")
            ]
        ).properties(
            height=max(350, len(subset) * 23)
        )

        st.altair_chart(
            mae_chart,
            width="stretch"
        )

        st.divider()

        # Source-wise RMSE chart

        st.markdown("### 2. Source-wise RMSE")

        rmse_chart = alt.Chart(subset).mark_bar(
            cornerRadiusEnd=4
        ).encode(
            x=alt.X(
                "RMSE_MPa:Q",
                title="RMSE (MPa)"
            ),
            y=alt.Y(
                "Held_out_group:N",
                sort="-x",
                title="Held-out Reference Group"
            ),
            tooltip=[
                "Source:N",
                "Held_out_group:N",
                "Test_records:Q",
                alt.Tooltip("RMSE_MPa:Q", format=".3f")
            ]
        ).properties(
            height=max(350, len(subset) * 23)
        )

        st.altair_chart(
            rmse_chart,
            width="stretch"
        )

        st.divider()

        # Detailed table

        st.markdown("### 3. Reference-wise Metrics Table")

        display_columns = [
            "Held_out_group",
            "Source",
            "Train_records",
            "Test_records",
            "MAE_MPa",
            "RMSE_MPa",
            "R2"
        ]

        st.dataframe(
            subset[display_columns].round(3),
            width="stretch",
            hide_index=True
        )

        st.warning(
            "R² can be highly unstable for small held-out groups. "
            "Always interpret it alongside Test_records, MAE and RMSE. "
            "These are reference-wise validation results, not "
            "independent laboratory replications."
        )


# =====================================================
# 12. DATASET OVERVIEW
# =====================================================

elif page == "Dataset Overview":

    st.markdown("## Dataset Overview")

    st.caption(
        "Summary of records used in the research prototype."
    )

    total = len(data)

    records_7 = len(
        data[data["Curing age"] == 7]
    )

    records_28 = len(
        data[data["Curing age"] == 28]
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Model Records", total)
    c2.metric("7-Day Records", records_7)
    c3.metric("28-Day Records", records_28)

    st.divider()

    st.markdown("### Dataset Preview")

    st.dataframe(
        data.head(20),
        width="stretch",
        hide_index=True
    )

    st.markdown("### Model Input Features")

    st.write(", ".join(FEATURES))

    st.write("**Prediction Target:** Compressive Strength (CS)")


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; opacity:0.7;">

    <b>MetaPredict</b>

    <br>

    SCM-Based Modified Concrete Research Platform

    <br>

    Python | Streamlit | Machine Learning

    <br><br>

    Academic Research Prototype | 2026

    </div>
    """,
    unsafe_allow_html=True
)
