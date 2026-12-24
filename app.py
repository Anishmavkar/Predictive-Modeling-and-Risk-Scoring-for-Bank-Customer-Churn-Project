
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go



# =========================================================
# 1. PAGE CONFIGURATION AND CUSTOM CSS
# =========================================================

import streamlit as st

st.set_page_config(
    page_title="European Bank | Churn Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

/* Main Dashboard Background */
.main {
    background-color: #f7f9fc;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background-color: #14213d;
}

[data-testid="stSidebar"] * {
    color: #ffffff;
}

/* Dashboard Title */
.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #14213d;
}

/* Subtitle */
.subtitle {
    color: #64748b;
    font-size: 15px;
}

/* KPI Cards */
div[data-testid="stMetric"] {
    background-color: #ffffff !important;
    padding: 22px 18px !important;
    border-radius: 12px !important;
    border: 1px solid #dbe3ef !important;
    box-shadow: 0 3px 10px rgba(0,0,0,0.06) !important;
}

/* KPI Labels - Total Customers, Churned Customers,
   Retained Customers, Churn Rate */
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p,
div[data-testid="stMetricLabel"] label,
div[data-testid="stMetricLabel"] span {
    color: #14222d !important;
    font-size: 17px !important;
    font-weight: 400 !important;
    opacity: 1 !important;
    visibility: visible !important;
}

/* KPI Numbers */
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div {
    color: #14222d !important;
    font-size: 29px !important;
    font-weight: 500 !important;
    opacity: 1 !important;
}

/* KPI Delta */
div[data-testid="stMetricDelta"] {
    font-weight: 400 !important;
}

/* General Text Visibility */
.stMarkdown p {
    color: #334155;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 2. PROJECT FILE PATHS
# =========================================================

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "European_Bank_cleaned.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "best_churn_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "model_metrics.csv"
IMPORTANCE_PATH = ARTIFACT_DIR / "feature_importance.csv"





# =========================================================
# 3. CONSTANTS
# =========================================================

BASE_FEATURES = [
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary"
]

ENGINEERED_FEATURES = [
    "BalanceToSalary",
    "ProductDensity",
    "EngagementProduct",
    "AgeTenure"
]

DEFAULT_MODEL_FEATURES = BASE_FEATURES + ENGINEERED_FEATURES


# =========================================================
# 4. LOAD DATA AND MODEL
# =========================================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH)
    return None


@st.cache_data
def load_feature_importance():
    if IMPORTANCE_PATH.exists():
        return pd.read_csv(IMPORTANCE_PATH)
    return None


try:
    if not DATA_PATH.exists():
        st.error("Dataset not found: European_Bank_cleaned.csv")
        st.stop()

    if not MODEL_PATH.exists():
        st.error("Trained model not found in the artifacts folder.")
        st.stop()

    df = load_data()
    model = load_model()
    metrics_df = load_metrics()
    importance_df = load_feature_importance()

except Exception as e:
    st.error(f"Error loading project files: {e}")
    st.stop()


# =========================================================
# 5. DATA VALIDATION
# =========================================================

required_columns = BASE_FEATURES + ["Exited"]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    st.error(
        "The dataset is missing these required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()

df["Exited"] = pd.to_numeric(df["Exited"], errors="coerce")
df = df.dropna(subset=["Exited"]).copy()
df["Exited"] = df["Exited"].astype(int)


# =========================================================
# 6. FEATURE ENGINEERING
# =========================================================

def create_features(data):

    data = data.copy()

    data["Balance"] = pd.to_numeric(
        data["Balance"], errors="coerce"
    )

    data["EstimatedSalary"] = pd.to_numeric(
        data["EstimatedSalary"], errors="coerce"
    )

    data["Age"] = pd.to_numeric(data["Age"], errors="coerce")
    data["Tenure"] = pd.to_numeric(data["Tenure"], errors="coerce")

    data["NumOfProducts"] = pd.to_numeric(
        data["NumOfProducts"], errors="coerce"
    )

    data["IsActiveMember"] = pd.to_numeric(
        data["IsActiveMember"], errors="coerce"
    )

    # Balance to Salary Ratio
    salary = data["EstimatedSalary"].replace(0, np.nan)

    data["BalanceToSalary"] = (
        data["Balance"] / salary
    ).replace([np.inf, -np.inf], np.nan).fillna(0)

    # Product Density
    data["ProductDensity"] = (
        data["NumOfProducts"] / (data["Tenure"] + 1)
    ).replace([np.inf, -np.inf], np.nan).fillna(0)

    # Engagement Product
    data["EngagementProduct"] = (
        data["IsActiveMember"] * data["NumOfProducts"]
    )

    # Age Tenure
    data["AgeTenure"] = data["Age"] * data["Tenure"]

    return data


# =========================================================
# 7. PREPARE MODEL INPUT
# =========================================================

def prepare_model_input(data):

    data = create_features(data)

    # Remove identifiers and target columns
    columns_to_drop = [
        "RowNumber",
        "CustomerId",
        "Surname",
        "Year",
        "Exited",
        "Churn_Probability",
        "Predicted_Exited",
        "Risk_Level"
    ]

    data = data.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    # Use the exact feature columns used during training
    expected_features = getattr(
        model, "feature_names_in_", DEFAULT_MODEL_FEATURES
    )

    expected_features = list(expected_features)

    missing = [
        col for col in expected_features if col not in data.columns
    ]

    if missing:
        raise ValueError(
            "Missing model input features: " + ", ".join(missing)
        )

    return data[expected_features]


# =========================================================
# 8. PREDICTION FUNCTION
# =========================================================

def predict_customers(data):

    model_input = prepare_model_input(data)

    predictions = model.predict(model_input)

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(model_input)[:, 1]

    elif hasattr(model, "decision_function"):

        scores = model.decision_function(model_input)

        probabilities = 1 / (1 + np.exp(-scores))

    else:

        probabilities = predictions.astype(float)

    results = data.copy()

    results["Churn_Probability"] = probabilities
    results["Predicted_Exited"] = predictions.astype(int)

    results["Risk_Level"] = pd.cut(
        probabilities,
        bins=[-0.001, 0.30, 0.60, 1.001],
        labels=["Low", "Medium", "High"]
    ).astype(str)

    return results


# =========================================================
# 9. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🏦 European Bank")
st.sidebar.caption("Customer Churn Prediction System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Churn Analysis",
        "Customer Prediction",
        "Batch Prediction",
        "Model Insights"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Machine Learning Powered Customer Churn Analysis"
)


# =========================================================
# 10. OVERVIEW DASHBOARD
# =========================================================

if page == "Overview":

    st.markdown(
        '<p class="main-title">Customer Churn Dashboard</p>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="subtitle">European Bank Customer Analytics</p>',
        unsafe_allow_html=True
    )

    total_customers = len(df)

    churned = int((df["Exited"] == 1).sum())
    retained = int((df["Exited"] == 0).sum())

    churn_rate = (
        churned / total_customers * 100
        if total_customers else 0
    )

    avg_age = df["Age"].mean()
    avg_balance = df["Balance"].mean()
    avg_salary = df["EstimatedSalary"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Customers", f"{total_customers:,}")
    col2.metric("Churned Customers", f"{churned:,}")
    col3.metric("Retained Customers", f"{retained:,}")
    col4.metric("Churn Rate", f"{churn_rate:.2f}%")

    st.markdown("---")

    st.subheader("Customer Overview")

    col1, col2 = st.columns(2)

    with col1:

        fig = px.pie(
            names=["Retained", "Churned"],
            values=[retained, churned],
            hole=0.55,
            title="Customer Churn Distribution",
            color_discrete_sequence=["#2563eb", "#ef4444"]
        )

        fig.update_layout(
            legend_title_text="Customer Status"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        geography_counts = df["Geography"].value_counts().reset_index()

        geography_counts.columns = ["Geography", "Customers"]

        fig = px.bar(
            geography_counts,
            x="Geography",
            y="Customers",
            title="Customers by Geography",
            color="Geography",
            text="Customers"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Customer Statistics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Average Customer Age", f"{avg_age:.1f} years")
    col2.metric("Average Balance", f"{avg_balance:,.2f}")
    col3.metric("Average Estimated Salary", f"{avg_salary:,.2f}")


# =========================================================
# 11. CHURN ANALYSIS
# =========================================================

elif page == "Churn Analysis":

    st.title("📊 Customer Churn Analysis")

    st.write(
        "Explore customer churn patterns across different "
        "demographic and banking characteristics."
    )

    col1, col2 = st.columns(2)

    with col1:

        fig = px.histogram(
            df,
            x="Age",
            color="Exited",
            barmode="overlay",
            title="Churn Distribution by Age",
            color_discrete_sequence=["#2563eb", "#ef4444"],
            labels={"Exited": "Churn Status"}
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        gender_churn = (
            df.groupby("Gender", as_index=False)["Exited"]
            .mean()
        )

        gender_churn["Churn Rate"] = (
            gender_churn["Exited"] * 100
        )

        fig = px.bar(
            gender_churn,
            x="Gender",
            y="Churn Rate",
            title="Churn Rate by Gender",
            text_auto=".2f"
        )

        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:

        geography_churn = (
            df.groupby("Geography", as_index=False)["Exited"]
            .mean()
        )

        geography_churn["Churn Rate"] = (
            geography_churn["Exited"] * 100
        )

        fig = px.bar(
            geography_churn,
            x="Geography",
            y="Churn Rate",
            title="Churn Rate by Geography",
            text_auto=".2f"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        products_churn = (
            df.groupby("NumOfProducts", as_index=False)["Exited"]
            .mean()
        )

        products_churn["Churn Rate"] = (
            products_churn["Exited"] * 100
        )

        fig = px.bar(
            products_churn,
            x="NumOfProducts",
            y="Churn Rate",
            title="Churn Rate by Number of Products",
            text_auto=".2f"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Activity and Credit Card Analysis")

    col1, col2 = st.columns(2)

    with col1:

        activity_churn = (
            df.groupby("IsActiveMember", as_index=False)["Exited"]
            .mean()
        )

        activity_churn["Customer Type"] = (
            activity_churn["IsActiveMember"]
            .map({0: "Inactive", 1: "Active"})
        )

        activity_churn["Churn Rate"] = (
            activity_churn["Exited"] * 100
        )

        fig = px.bar(
            activity_churn,
            x="Customer Type",
            y="Churn Rate",
            title="Churn Rate by Activity Status",
            text_auto=".2f"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:

        card_churn = (
            df.groupby("HasCrCard", as_index=False)["Exited"]
            .mean()
        )

        card_churn["Card Status"] = (
            card_churn["HasCrCard"]
            .map({0: "No Card", 1: "Has Card"})
        )

        card_churn["Churn Rate"] = (
            card_churn["Exited"] * 100
        )

        fig = px.bar(
            card_churn,
            x="Card Status",
            y="Churn Rate",
            title="Churn Rate by Credit Card Status",
            text_auto=".2f"
        )

        st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 12. INDIVIDUAL CUSTOMER PREDICTION
# =========================================================

elif page == "Customer Prediction":

    st.title("🔍 Individual Customer Churn Prediction")

    st.write(
        "Enter customer details to estimate the probability "
        "of customer churn."
    )

    geography_options = sorted(
        df["Geography"].dropna().astype(str).unique().tolist()
    )

    gender_options = sorted(
        df["Gender"].dropna().astype(str).unique().tolist()
    )

    if not geography_options or not gender_options:
        st.error("Geography or Gender values are missing in the dataset.")

    else:

        with st.form("customer_prediction_form"):

            col1, col2 = st.columns(2)

            with col1:

                credit_score = st.number_input(
                    "Credit Score",
                    min_value=300,
                    max_value=900,
                    value=650
                )

                geography = st.selectbox(
                    "Geography",
                    geography_options
                )

                gender = st.selectbox(
                    "Gender",
                    gender_options
                )

                age = st.number_input(
                    "Age",
                    min_value=18,
                    max_value=100,
                    value=35
                )

                tenure = st.number_input(
                    "Tenure",
                    min_value=0,
                    max_value=10,
                    value=5
                )

            with col2:

                balance = st.number_input(
                    "Account Balance",
                    min_value=0.0,
                    value=50000.0,
                    step=1000.0
                )

                products = st.number_input(
                    "Number of Products",
                    min_value=1,
                    max_value=4,
                    value=2
                )

                card = st.selectbox(
                    "Has Credit Card?",
                    [1, 0],
                    format_func=lambda x: "Yes" if x == 1 else "No"
                )

                active = st.selectbox(
                    "Is Active Member?",
                    [1, 0],
                    format_func=lambda x: "Yes" if x == 1 else "No"
                )

                salary = st.number_input(
                    "Estimated Salary",
                    min_value=0.0,
                    value=75000.0,
                    step=1000.0
                )

            submitted = st.form_submit_button(
                "Predict Customer Churn",
                use_container_width=True
            )

        if submitted:

            customer = pd.DataFrame([{
                "CreditScore": credit_score,
                "Geography": geography,
                "Gender": gender,
                "Age": age,
                "Tenure": tenure,
                "Balance": balance,
                "NumOfProducts": products,
                "HasCrCard": card,
                "IsActiveMember": active,
                "EstimatedSalary": salary
            }])

            try:

                result = predict_customers(customer)

                probability = float(
                    result["Churn_Probability"].iloc[0]
                )

                prediction = int(
                    result["Predicted_Exited"].iloc[0]
                )

                risk = result["Risk_Level"].iloc[0]

                st.markdown("---")
                st.subheader("Prediction Result")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Churn Probability",
                    f"{probability * 100:.2f}%"
                )

                col2.metric(
                    "Predicted Status",
                    "Churn" if prediction == 1 else "Retained"
                )

                col3.metric("Risk Level", risk)

                st.progress(
                    min(max(probability, 0.0), 1.0)
                )

                if prediction == 1:
                    st.error(
                        "This customer is predicted to leave the bank."
                    )
                else:
                    st.success(
                        "This customer is predicted to remain with the bank."
                    )

            except Exception as e:

                st.error(f"Prediction failed: {e}")


# =========================================================
# 13. BATCH CUSTOMER PREDICTION
# =========================================================

elif page == "Batch Prediction":

    st.title("📁 Batch Customer Churn Prediction")

    st.write(
        "Upload a CSV file containing customer details "
        "to predict churn for multiple customers."
    )

    st.info(
        "Your CSV must contain these 10 original input columns: "
        + ", ".join(BASE_FEATURES)
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Data Preview")

            st.dataframe(
                batch_data.head(),
                use_container_width=True
            )

            if st.button(
                "Run Batch Prediction",
                use_container_width=True
            ):

                missing = [
                    col for col in BASE_FEATURES
                    if col not in batch_data.columns
                ]

                if missing:

                    st.error(
                        "Missing required columns: "
                        + ", ".join(missing)
                    )

                else:

                    try:

                        results = predict_customers(batch_data)

                        st.success(
                            "Batch predictions completed successfully!"
                        )

                        total = len(results)

                        churn_count = int(
                            (results["Predicted_Exited"] == 1).sum()
                        )

                        retained_count = total - churn_count

                        col1, col2, col3 = st.columns(3)

                        col1.metric("Total Customers", total)
                        col2.metric("Predicted Churn", churn_count)
                        col3.metric("Predicted Retained", retained_count)

                        st.subheader("Prediction Results")

                        st.dataframe(
                            results,
                            use_container_width=True
                        )

                        csv_data = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "Download Prediction Results",
                            data=csv_data,
                            file_name="customer_churn_predictions.csv",
                            mime="text/csv",
                            use_container_width=True
                        )

                    except Exception as e:

                        st.error(f"Batch prediction failed: {e}")

        except Exception as e:

            st.error(f"Unable to read uploaded CSV: {e}")


# =========================================================
# 14. MODEL INSIGHTS
# =========================================================

elif page == "Model Insights":

    st.title("📈 Machine Learning Model Insights")

    st.write(
        "Explore model performance, feature importance, "
        "and evaluation visualizations."
    )

    # Best model name
    best_model_path = ARTIFACT_DIR / "best_model_name.txt"

    if best_model_path.exists():

        best_model_name = best_model_path.read_text(
            encoding="utf-8"
        ).strip()

        st.success(f"Selected Best Model: {best_model_name}")

    # Model performance metrics
    st.subheader("Model Performance Comparison")

    if metrics_df is not None and not metrics_df.empty:

        st.dataframe(
            metrics_df,
            use_container_width=True
        )

        numeric_columns = metrics_df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:

            metric_options = [
                col for col in numeric_columns
                if col.lower() not in ["id", "index"]
            ]

            if metric_options:

                selected_metric = st.selectbox(
                    "Select Performance Metric",
                    metric_options,
                    index=(
                        metric_options.index("ROC_AUC")
                        if "ROC_AUC" in metric_options
                        else 0
                    )
                )

                name_column = next(
                    (
                        col for col in metrics_df.columns
                        if col not in numeric_columns
                    ),
                    None
                )

                if name_column:

                    fig = px.bar(
                        metrics_df,
                        x=name_column,
                        y=selected_metric,
                        title=f"Model Comparison - {selected_metric}",
                        text_auto=".3f"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

    else:

        st.warning("Model metrics file was not found.")

    st.markdown("---")

    # Feature importance
    st.subheader("Feature Importance")

    if importance_df is not None and not importance_df.empty:

        st.dataframe(
            importance_df,
            use_container_width=True
        )

        numeric_columns = importance_df.select_dtypes(
            include=np.number
        ).columns.tolist()

        feature_column = next(
            (
                col for col in importance_df.columns
                if col.lower() in ["feature", "features", "feature_name"]
            ),
            None
        )

        if feature_column and numeric_columns:

            importance_column = next(
                (
                    col for col in numeric_columns
                    if col.lower() not in ["id", "index"]
                ),
                None
            )

            if importance_column:

                plot_data = importance_df.sort_values(
                    importance_column,
                    ascending=True
                ).tail(15)

                fig = px.bar(
                    plot_data,
                    x=importance_column,
                    y=feature_column,
                    orientation="h",
                    title="Top 15 Important Features"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    else:

        st.warning("Feature importance CSV was not found.")

    st.markdown("---")

    # Saved evaluation images
    st.subheader("Model Evaluation Visualizations")

    image_files = {
        "Confusion Matrix": "confusion_matrix.png",
        "ROC Curves": "roc_curves.png",
        "Feature Importance Plot": "feature_importance.png",
        "Partial Dependence Plots": "pdp_plots.png",
        "SHAP Summary Plot": "shap_summary.png"
    }

    for title, filename in image_files.items():

        image_path = ARTIFACT_DIR / filename

        if image_path.exists():

            with st.expander(title):

                st.image(
                    str(image_path),
                    use_container_width=True
                )

        else:

            st.caption(f"{filename} not found.")


# =========================================================
# 15. FOOTER
# =========================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:gray;">
        European Bank Customer Churn Prediction |
        Machine Learning Project
    </div>
    """,
    unsafe_allow_html=True
)
