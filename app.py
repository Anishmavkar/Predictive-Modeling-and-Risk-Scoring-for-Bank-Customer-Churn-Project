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

st.set_page_config(
    page_title="European Bank | Churn Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}

[data-testid="stSidebar"] {
    background-color: #14213d;
}

[data-testid="stSidebar"] * {
    color: #ffffff;
}

.main-title {
    font-size: 32px;
    font-weight: 700;
    color: #14213d;
    margin-bottom: 0;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
    margin-top: 4px;
}

div[data-testid="stMetric"] {
    background-color: #ffffff !important;
    padding: 20px 18px !important;
    border-radius: 12px !important;
    border: 1px solid #dbe3ef !important;
    box-shadow: 0 3px 10px rgba(0,0,0,0.06) !important;
}

div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p,
div[data-testid="stMetricLabel"] label,
div[data-testid="stMetricLabel"] span {
    color: #14222d !important;
    font-size: 16px !important;
    font-weight: 500 !important;
    opacity: 1 !important;
    visibility: visible !important;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] div {
    color: #14222d !important;
    font-size: 28px !important;
    font-weight: 600 !important;
    opacity: 1 !important;
}

.stMarkdown p {
    color: #334155;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 2. PROJECT FILE PATHS (UNCHANGED)
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "European_Bank_cleaned.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"

MODEL_PATH = ARTIFACT_DIR / "best_churn_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "model_metrics.csv"
IMPORTANCE_PATH = ARTIFACT_DIR / "feature_importance.csv"


# =========================================================
# 3. CONSTANTS (UNCHANGED)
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
missing_columns = [col for col in required_columns if col not in df.columns]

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
# 6. FEATURE ENGINEERING (UNCHANGED)
# =========================================================

def create_features(data):
    data = data.copy()

    data["Balance"] = pd.to_numeric(data["Balance"], errors="coerce")
    data["EstimatedSalary"] = pd.to_numeric(data["EstimatedSalary"], errors="coerce")
    data["Age"] = pd.to_numeric(data["Age"], errors="coerce")
    data["Tenure"] = pd.to_numeric(data["Tenure"], errors="coerce")
    data["NumOfProducts"] = pd.to_numeric(data["NumOfProducts"], errors="coerce")
    data["IsActiveMember"] = pd.to_numeric(data["IsActiveMember"], errors="coerce")

    salary = data["EstimatedSalary"].replace(0, np.nan)
    data["BalanceToSalary"] = (
        data["Balance"] / salary
    ).replace([np.inf, -np.inf], np.nan).fillna(0)

    data["ProductDensity"] = (
        data["NumOfProducts"] / (data["Tenure"] + 1)
    ).replace([np.inf, -np.inf], np.nan).fillna(0)

    data["EngagementProduct"] = data["IsActiveMember"] * data["NumOfProducts"]
    data["AgeTenure"] = data["Age"] * data["Tenure"]

    return data


# =========================================================
# 7. PREPARE MODEL INPUT (UNCHANGED)
# =========================================================

def prepare_model_input(data):
    data = create_features(data)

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

    data = data.drop(columns=columns_to_drop, errors="ignore")

    expected_features = list(
        getattr(model, "feature_names_in_", DEFAULT_MODEL_FEATURES)
    )

    missing = [col for col in expected_features if col not in data.columns]
    if missing:
        raise ValueError("Missing model input features: " + ", ".join(missing))

    return data[expected_features]


# =========================================================
# 8. PREDICTION FUNCTION (UNCHANGED LOGIC)
# =========================================================

def predict_customers(data, threshold=0.50):
    model_input = prepare_model_input(data)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(model_input)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(model_input)
        probabilities = 1 / (1 + np.exp(-scores))
    else:
        probabilities = model.predict(model_input).astype(float)

    predictions = (probabilities >= threshold).astype(int)

    results = data.copy()
    results["Churn_Probability"] = probabilities
    results["Predicted_Exited"] = predictions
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
st.sidebar.info("Machine Learning Powered Customer Churn Analysis")


# =========================================================
# 10. OVERVIEW DASHBOARD (INTERACTIVE FILTERS)
# =========================================================

if page == "Overview":
    st.markdown('<p class="main-title">Customer Churn Dashboard</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Interactive European Bank Customer Analytics</p>', unsafe_allow_html=True)

    with st.expander("Filter Overview Data", expanded=True):
        f1, f2, f3 = st.columns(3)
        geo_opts = sorted(df["Geography"].dropna().astype(str).unique().tolist())
        gen_opts = sorted(df["Gender"].dropna().astype(str).unique().tolist())

        sel_geo = f1.multiselect("Geography", geo_opts, default=geo_opts)
        sel_gen = f2.multiselect("Gender", gen_opts, default=gen_opts)
        sel_active = f3.selectbox("Activity Status", ["All", "Active Only", "Inactive Only"])

    view_df = df[
        df["Geography"].astype(str).isin(sel_geo)
        & df["Gender"].astype(str).isin(sel_gen)
    ].copy()
    if sel_active == "Active Only":
        view_df = view_df[view_df["IsActiveMember"] == 1]
    elif sel_active == "Inactive Only":
        view_df = view_df[view_df["IsActiveMember"] == 0]

    total_customers = len(view_df)
    churned = int((view_df["Exited"] == 1).sum())
    retained = int((view_df["Exited"] == 0).sum())
    churn_rate = (churned / total_customers * 100) if total_customers else 0.0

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
        fig.update_layout(legend_title_text="Customer Status")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        geography_counts = view_df["Geography"].value_counts().reset_index()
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

    if total_customers > 0:
        c1, c2, c3 = st.columns(3)
        c1.metric("Average Customer Age", f"{view_df['Age'].mean():.1f} years")
        c2.metric("Average Balance", f"{view_df['Balance'].mean():,.2f}")
        c3.metric("Average Estimated Salary", f"{view_df['EstimatedSalary'].mean():,.2f}")
    else:
        st.warning("No customers match the selected filters.")


# =========================================================
# 11. CHURN ANALYSIS (INTERACTIVE EXPLORER)
# =========================================================

elif page == "Churn Analysis":
    st.title("📊 Customer Churn Analysis")
    st.write("Explore customer churn patterns across demographic and banking characteristics.")

    metric_col = st.selectbox(
        "Choose a numerical feature to inspect distribution",
        ["Age", "Balance", "CreditScore", "EstimatedSalary", "Tenure"]
    )

    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(
            df,
            x=metric_col,
            color="Exited",
            barmode="overlay",
            title=f"Churn Distribution by {metric_col}",
            color_discrete_sequence=["#2563eb", "#ef4444"],
            labels={"Exited": "Churn Status"}
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        sample_df = df.sample(min(2000, len(df)), random_state=42)
        fig = px.scatter(
            sample_df,
            x="Age",
            y="Balance",
            color=sample_df["Exited"].map({0: "Retained", 1: "Churned"}),
            opacity=0.6,
            title="Age vs. Balance by Churn Status",
            color_discrete_map={"Retained": "#2563eb", "Churned": "#ef4444"},
            labels={"color": "Status"}
        )
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        geography_churn = df.groupby("Geography", as_index=False)["Exited"].mean()
        geography_churn["Churn Rate"] = geography_churn["Exited"] * 100
        fig = px.bar(
            geography_churn,
            x="Geography",
            y="Churn Rate",
            title="Churn Rate by Geography (%)",
            text_auto=".2f",
            color="Geography"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        products_churn = df.groupby("NumOfProducts", as_index=False)["Exited"].mean()
        products_churn["Churn Rate"] = products_churn["Exited"] * 100
        fig = px.bar(
            products_churn,
            x="NumOfProducts",
            y="Churn Rate",
            title="Churn Rate by Number of Products (%)",
            text_auto=".2f"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Activity, Gender & Credit Card Analysis")

    col1, col2, col3 = st.columns(3)
    with col1:
        activity_churn = df.groupby("IsActiveMember", as_index=False)["Exited"].mean()
        activity_churn["Customer Type"] = activity_churn["IsActiveMember"].map({0: "Inactive", 1: "Active"})
        activity_churn["Churn Rate"] = activity_churn["Exited"] * 100
        st.plotly_chart(
            px.bar(activity_churn, x="Customer Type", y="Churn Rate", title="By Activity (%)", text_auto=".2f"),
            use_container_width=True
        )

    with col2:
        gender_churn = df.groupby("Gender", as_index=False)["Exited"].mean()
        gender_churn["Churn Rate"] = gender_churn["Exited"] * 100
        st.plotly_chart(
            px.bar(gender_churn, x="Gender", y="Churn Rate", title="By Gender (%)", text_auto=".2f"),
            use_container_width=True
        )

    with col3:
        card_churn = df.groupby("HasCrCard", as_index=False)["Exited"].mean()
        card_churn["Card Status"] = card_churn["HasCrCard"].map({0: "No Card", 1: "Has Card"})
        card_churn["Churn Rate"] = card_churn["Exited"] * 100
        st.plotly_chart(
            px.bar(card_churn, x="Card Status", y="Churn Rate", title="By Credit Card (%)", text_auto=".2f"),
            use_container_width=True
        )


# =========================================================
# 12. INDIVIDUAL CUSTOMER PREDICTION + WHAT-IF SIMULATOR
# =========================================================

elif page == "Customer Prediction":
    st.title("🔍 Individual Customer Churn Prediction")
    st.write("Score a single customer and run live What-If retention scenarios.")

    geography_options = sorted(df["Geography"].dropna().astype(str).unique().tolist())
    gender_options = sorted(df["Gender"].dropna().astype(str).unique().tolist())

    if not geography_options or not gender_options:
        st.error("Geography or Gender values are missing in the dataset.")
    else:
        tab_score, tab_sim = st.tabs(["Risk Calculator", "What-If Simulator"])

        with tab_score:
            col1, col2 = st.columns(2)
            with col1:
                credit_score = st.number_input("Credit Score", 300, 900, 650)
                geography = st.selectbox("Geography", geography_options)
                gender = st.selectbox("Gender", gender_options)
                age = st.number_input("Age", 18, 100, 35)
                tenure = st.number_input("Tenure", 0, 10, 5)

            with col2:
                balance = st.number_input("Account Balance", min_value=0.0, value=50000.0, step=1000.0)
                products = st.number_input("Number
