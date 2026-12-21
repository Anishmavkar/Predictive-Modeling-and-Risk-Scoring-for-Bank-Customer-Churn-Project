
# ============================================================
# BANK CUSTOMER CHURN PREDICTION
# INTERACTIVE STREAMLIT DASHBOARD
# ============================================================

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "European_Bank_cleaned.csv"

MODEL_PATH = (
    BASE_DIR / "artifacts" / "best_churn_model.joblib"
)

METRICS_PATH = (
    BASE_DIR / "artifacts" / "model_metrics.csv"
)

IMPORTANCE_PATH = (
    BASE_DIR / "artifacts" / "feature_importance.csv"
)

st.set_page_config(
    page_title="Bank Customer Churn Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e6eaf0;
    box-shadow: 0 2px 5px rgba(0,0,0,0.04);
}

[data-testid="stMetricLabel"] {
    font-weight: 600;
}

h1, h2, h3 {
    color: #17365D;
}

div[data-testid="stSidebar"] {
    background-color: #102A43;
}

div[data-testid="stSidebar"] * {
    color: white;
}

div[data-testid="stSidebar"] .stRadio label {
    color: white;
}

.stButton button {
    background-color: #1769AA;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

.stButton button:hover {
    background-color: #0F4C81;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD DATASET AND TRAINED MODEL
# ============================================================

@st.cache_data
def load_dataset():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. "
            "Run bank_churn.py first."
        )

    return joblib.load(MODEL_PATH)


try:

    df = load_dataset()

    model = load_model()

except Exception as error:

    st.error(f"Application loading error: {error}")

    st.info(
        "Check that your cleaned CSV and trained model "
        "are available in the correct project folders."
    )

    st.stop()


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

def add_engineered_features(data):

    data = data.copy()

    # Balance to salary ratio
    salary = pd.to_numeric(
        data["EstimatedSalary"],
        errors="coerce"
    ).replace(0, np.nan)

    balance = pd.to_numeric(
        data["Balance"],
        errors="coerce"
    )

    data["BalanceToSalary"] = (
        balance / salary
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0.0)

    # Product density
    data["ProductDensity"] = (
        data["NumOfProducts"] /
        (data["Tenure"] + 1.0)
    )

    # Engagement product
    data["EngagementProduct"] = (
        data["IsActiveMember"] *
        data["NumOfProducts"]
    )

    # Age and tenure relationship
    data["AgeTenure"] = (
        data["Age"] *
        data["Tenure"]
    )

    return data


# ============================================================
# 5. PREPARE INPUT FOR MODEL
# ============================================================

def prepare_model_input(data):

    data = data.copy()

    data = add_engineered_features(data)

    # Exclude identifiers and target
    data = data.drop(
        columns=[
            "RowNumber",
            "CustomerId",
            "Surname",
            "Year",
            "Exited"
        ],
        errors="ignore"
    )

    # Obtain exact feature columns used during training
    expected_columns = getattr(
        model,
        "feature_names_in_",
        None
    )

    if expected_columns is None:

        expected_columns = [
            "CreditScore",
            "Geography",
            "Gender",
            "Age",
            "Tenure",
            "Balance",
            "NumOfProducts",
            "HasCrCard",
            "IsActiveMember",
            "EstimatedSalary",
            "BalanceToSalary",
            "ProductDensity",
            "EngagementProduct",
            "AgeTenure"
        ]

    expected_columns = list(expected_columns)

    missing_columns = [
        col for col in expected_columns
        if col not in data.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing model features: {missing_columns}"
        )

    return data[expected_columns]


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🏦 Bank Analytics")

st.sidebar.markdown("---")

st.sidebar.subheader("Navigation")

page = st.sidebar.radio(

    "Select Dashboard",

    [
        "Overview",
        "Churn Analysis",
        "Customer Prediction",
        "Batch Prediction",
        "Model Insights"
    ]

)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Bank Customer Churn Prediction"
)

st.sidebar.caption(
    "Machine Learning Analytics Dashboard"
)


# ============================================================
# 7. DATA PREPARATION FOR DASHBOARD
# ============================================================

if "Exited" not in df.columns:

    st.error("Exited target column not found in dataset.")

    st.stop()

df["Exited"] = pd.to_numeric(
    df["Exited"],
    errors="coerce"
)

df = df.dropna(
    subset=["Exited"]
).copy()

if not df["Exited"].isin([0, 1]).all():

    st.error("Exited must contain only 0 and 1.")

    st.stop()

df["Exited"] = df["Exited"].astype(int)

total_customers = len(df)

churned_customers = int(
    (df["Exited"] == 1).sum()
)

retained_customers = int(
    (df["Exited"] == 0).sum()
)

churn_rate = (
    churned_customers / total_customers * 100
    if total_customers > 0 else 0
)

retention_rate = (
    retained_customers / total_customers * 100
    if total_customers > 0 else 0
)


# ============================================================
# 8. OVERVIEW DASHBOARD
# ============================================================

if page == "Overview":

    st.title("🏦 Bank Customer Churn Dashboard")

    st.markdown(
        "### Customer Retention & Churn Performance"
    )

    st.write(
        "Monitor customer activity, retention performance "
        "and churn patterns using machine learning analytics."
    )

    st.markdown("---")

    # KPI CARDS

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    col4.metric(
        "Retention Rate",
        f"{retention_rate:.2f}%"
    )

    st.markdown("---")

    # CUSTOMER DISTRIBUTION

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Customer Churn Distribution")

        churn_data = pd.DataFrame({

            "Customer Status": [
                "Retained",
                "Churned"
            ],

            "Customers": [
                retained_customers,
                churned_customers
            ]

        })

        fig = px.pie(

            churn_data,

            names="Customer Status",

            values="Customers",

            hole=0.55,

            color="Customer Status",

            color_discrete_map={
                "Retained": "#2878B5",
                "Churned": "#E45756"
            }

        )

        fig.update_layout(
            height=400,
            legend_title="Status"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("Customer Distribution by Geography")

        if "Geography" in df.columns:

            geo_data = (
                df.groupby("Geography")["Exited"]
                .count()
                .reset_index(name="Customers")
            )

            fig = px.bar(

                geo_data,

                x="Geography",

                y="Customers",

                color="Geography",

                text="Customers",

                title="Customers by Country"

            )

            fig.update_layout(
                height=400,
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.markdown("---")

    # CHURN BY GENDER AND AGE

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Churn by Gender")

        if "Gender" in df.columns:

            gender_data = (
                df.groupby("Gender")["Exited"]
                .mean()
                .mul(100)
                .reset_index(name="Churn Rate")
            )

            fig = px.bar(

                gender_data,

                x="Gender",

                y="Churn Rate",

                color="Gender",

                text_auto=".2f",

                title="Gender-wise Churn Rate (%)"

            )

            fig.update_layout(
                showlegend=False,
                height=350
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with col2:

        st.subheader("Customer Age Distribution")

        if "Age" in df.columns:

            fig = px.histogram(

                df,

                x="Age",

                color="Exited",

                nbins=30,

                barmode="overlay",

                opacity=0.75,

                color_discrete_map={
                    0: "#2878B5",
                    1: "#E45756"
                },

                labels={
                    "Exited": "Churn Status"
                }

            )

            fig.update_layout(
                height=350
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.markdown("---")

    st.subheader("Recent Customer Records")

    display_columns = [
        col for col in [
            "CustomerId",
            "Geography",
            "Gender",
            "Age",
            "Balance",
            "NumOfProducts",
            "IsActiveMember",
            "Exited"
        ]
        if col in df.columns
    ]

    st.dataframe(
        df[display_columns].head(10),
        use_container_width=True
    )


# ============================================================
# 9. CHURN ANALYSIS DASHBOARD
# ============================================================

elif page == "Churn Analysis":

    st.title("📊 Customer Churn Analysis")

    st.write(
        "Explore customer churn patterns across "
        "different demographic and banking attributes."
    )

    st.markdown("---")

    # GEOGRAPHY ANALYSIS

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Churn by Geography")

        if "Geography" in df.columns:

            geo_churn = (
                df.groupby("Geography")["Exited"]
                .mean()
                .mul(100)
                .reset_index(name="Churn Rate")
            )

            fig = px.bar(

                geo_churn,

                x="Geography",

                y="Churn Rate",

                color="Geography",

                text_auto=".2f"

            )

            fig.update_layout(
                height=400,
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with col2:

        st.subheader("Churn by Number of Products")

        if "NumOfProducts" in df.columns:

            product_churn = (
                df.groupby("NumOfProducts")["Exited"]
                .mean()
                .mul(100)
                .reset_index(name="Churn Rate")
            )

            product_churn["NumOfProducts"] = (
                product_churn["NumOfProducts"].astype(str)
            )

            fig = px.bar(

                product_churn,

                x="NumOfProducts",

                y="Churn Rate",

                color="NumOfProducts",

                text_auto=".2f"

            )

            fig.update_layout(
                height=400,
                showlegend=False,
                xaxis_title="Number of Products"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.markdown("---")

    # ACTIVE MEMBER ANALYSIS

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Churn by Active Membership")

        if "IsActiveMember" in df.columns:

            active_data = (
                df.groupby("IsActiveMember")["Exited"]
                .mean()
                .mul(100)
                .reset_index(name="Churn Rate")
            )

            active_data["Member Status"] = (
                active_data["IsActiveMember"]
                .map({
                    0: "Inactive",
                    1: "Active"
                })
            )

            fig = px.bar(

                active_data,

                x="Member Status",

                y="Churn Rate",

                color="Member Status",

                text_auto=".2f"

            )

            fig.update_layout(
                height=350,
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with col2:

        st.subheader("Churn by Credit Card Ownership")

        if "HasCrCard" in df.columns:

            card_data = (
                df.groupby("HasCrCard")["Exited"]
                .mean()
                .mul(100)
                .reset_index(name="Churn Rate")
            )

            card_data["Credit Card"] = (
                card_data["HasCrCard"]
                .map({
                    0: "No Credit Card",
                    1: "Has Credit Card"
                })
            )

            fig = px.bar(

                card_data,

                x="Credit Card",

                y="Churn Rate",

                color="Credit Card",

                text_auto=".2f"

            )

            fig.update_layout(
                height=350,
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    st.markdown("---")

    # AGE-WISE CHURN

    st.subheader("Age Group-wise Churn Analysis")

    if "Age" in df.columns:

        age_df = df.copy()

        age_df["Age Group"] = pd.cut(

            age_df["Age"],

            bins=[0, 25, 35, 45, 55, 65, 100],

            labels=[
                "18-25",
                "26-35",
                "36-45",
                "46-55",
                "56-65",
                "65+"
            ]

        )

        age_churn = (
            age_df.groupby(
                "Age Group",
                observed=False
            )["Exited"]
            .mean()
            .mul(100)
            .reset_index(name="Churn Rate")
        )

        fig = px.line(

            age_churn,

            x="Age Group",

            y="Churn Rate",

            markers=True,

            text="Churn Rate",

            title="Churn Rate Across Age Groups"

        )

        fig.update_layout(
            height=400
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# ============================================================
# 10. INDIVIDUAL CUSTOMER CHURN PREDICTION
# ============================================================

elif page == "Customer Prediction":

    st.title("🔮 Customer Churn Prediction")

    st.write(
        "Enter customer details to predict the probability "
        "of customer churn using the trained machine learning model."
    )

    st.markdown("---")

    with st.form("customer_prediction_form"):

        st.subheader("Customer Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            credit_score = st.number_input(
                "Credit Score",
                min_value=300,
                max_value=900,
                value=650
            )

            geography_options = (
                sorted(df["Geography"].dropna().unique())
                if "Geography" in df.columns
                else ["France", "Germany", "Spain"]
            )

            geography = st.selectbox(
                "Geography",
                geography_options
            )

            gender_options = (
                sorted(df["Gender"].dropna().unique())
                if "Gender" in df.columns
                else ["Female", "Male"]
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

        with col2:

            tenure = st.number_input(
                "Tenure (Years)",
                min_value=0,
                max_value=10,
                value=5
            )

            balance = st.number_input(
                "Account Balance",
                min_value=0.0,
                value=50000.0,
                step=1000.0
            )

            num_products = st.number_input(
                "Number of Products",
                min_value=1,
                max_value=4,
                value=2
            )

            estimated_salary = st.number_input(
                "Estimated Salary",
                min_value=0.0,
                value=60000.0,
                step=1000.0
            )

        with col3:

            has_credit_card = st.selectbox(
                "Has Credit Card?",
                [1, 0],
                format_func=lambda x:
                "Yes" if x == 1 else "No"
            )

            active_member = st.selectbox(
                "Is Active Member?",
                [1, 0],
                format_func=lambda x:
                "Yes" if x == 1 else "No"
            )

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame({

            "CreditScore": [credit_score],

            "Geography": [geography],

            "Gender": [gender],

            "Age": [age],

            "Tenure": [tenure],

            "Balance": [balance],

            "NumOfProducts": [num_products],

            "HasCrCard": [has_credit_card],

            "IsActiveMember": [active_member],

            "EstimatedSalary": [estimated_salary]

        })

        try:

            model_input = prepare_model_input(
                input_data
            )

            probability = float(
                model.predict_proba(
                    model_input
                )[0, 1]
            )

            prediction = int(
                probability >= 0.50
            )

            st.markdown("---")

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Churn Probability",
                    f"{probability * 100:.2f}%"
                )

            with col2:

                st.metric(
                    "Retention Probability",
                    f"{(1 - probability) * 100:.2f}%"
                )

            # Risk classification
            if probability < 0.30:

                risk = "Low Risk"

                st.success(
                    "Low Risk: Customer is less likely to leave."
                )

            elif probability < 0.60:

                risk = "Medium Risk"

                st.warning(
                    "Medium Risk: Customer may require "
                    "additional engagement."
                )

            else:

                risk = "High Risk"

                st.error(
                    "High Risk: Customer has a higher "
                    "predicted likelihood of leaving."
                )

            status = (
                "Likely to Churn"
                if prediction == 1
                else "Likely to Stay"
            )

            st.markdown(
                f"### Prediction: {status}"
            )

            st.markdown(
                f"### Risk Category: {risk}"
            )

            # Probability gauge
            fig = go.Figure(
                go.Indicator(

                    mode="gauge+number",

                    value=probability * 100,

                    number={
                        "suffix": "%"
                    },

                    title={
                        "text": "Customer Churn Risk"
                    },

                    gauge={

                        "axis": {
                            "range": [0, 100]
                        },

                        "bar": {
                            "color": "#1769AA"
                        },

                        "steps": [

                            {
                                "range": [0, 30],
                                "color": "#D5F5E3"
                            },

                            {
                                "range": [30, 60],
                                "color": "#FCF3CF"
                            },

                            {
                                "range": [60, 100],
                                "color": "#FADBD8"
                            }

                        ]

                    }

                )
            )

            fig.update_layout(
                height=350
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )


# ============================================================
# 11. BATCH CUSTOMER PREDICTION
# ============================================================

elif page == "Batch Prediction":

    st.title("📁 Batch Customer Churn Prediction")

    st.write(
        "Upload a CSV containing multiple customer records "
        "to generate churn predictions in one operation."
    )

    st.info(
        "Upload a CSV with the same customer feature columns "
        "used during model training. You may include Exited "
        "for comparison, but it will not be used as an input."
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_df = pd.read_csv(
                uploaded_file
            )

            st.subheader("Uploaded Dataset Preview")

            st.dataframe(
                batch_df.head(10),
                use_container_width=True
            )

            if st.button(
                "Generate Batch Predictions",
                use_container_width=True
            ):

                batch_input = prepare_model_input(
                    batch_df
                )

                probabilities = (
                    model.predict_proba(
                        batch_input
                    )[:, 1]
                )

                predictions = (
                    probabilities >= 0.50
                ).astype(int)

                results_df = batch_df.copy()

                results_df["Churn_Probability"] = (
                    probabilities
                )

                results_df["Predicted_Exited"] = (
                    predictions
                )

                results_df["Risk_Category"] = pd.cut(

                    probabilities,

                    bins=[
                        -0.001,
                        0.30,
                        0.60,
                        1.001
                    ],

                    labels=[
                        "Low Risk",
                        "Medium Risk",
                        "High Risk"
                    ]

                ).astype(str)

                st.success(
                    "Batch predictions completed successfully!"
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Customers",
                    len(results_df)
                )

                col2.metric(
                    "Predicted Churn",
                    int(predictions.sum())
                )

                col3.metric(
                    "Predicted Retention",
                    int((predictions == 0).sum())
                )

                st.subheader("Prediction Results")

                st.dataframe(
                    results_df,
                    use_container_width=True
                )

                # Download results
                csv_data = results_df.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(

                    label="Download Predictions CSV",

                    data=csv_data,

                    file_name="bank_churn_predictions.csv",

                    mime="text/csv",

                    use_container_width=True

                )

        except Exception as error:

            st.error(
                f"Batch prediction error: {error}"
            )


# ============================================================
# 12. MODEL PERFORMANCE AND INSIGHTS
# ============================================================

elif page == "Model Insights":

    st.title("🤖 Machine Learning Model Insights")

    st.write(
        "Review model performance, evaluation metrics "
        "and the most influential churn prediction features."
    )

    st.markdown("---")

    # MODEL COMPARISON

    st.subheader("Model Performance Comparison")

    if METRICS_PATH.exists():

        metrics_df = pd.read_csv(
            METRICS_PATH
        )

        st.dataframe(
            metrics_df,
            use_container_width=True
        )

        metric_options = [
            col for col in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1_Score",
                "ROC_AUC",
                "CV_ROC_AUC"
            ]
            if col in metrics_df.columns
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

            fig = px.bar(

                metrics_df,

                x="Model",

                y=selected_metric,

                color="Model",

                text_auto=".4f",

                title=f"Model Comparison - {selected_metric}"

            )

            fig.update_layout(
                height=450,
                showlegend=False
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    else:

        st.warning(
            "Model metrics file not found. "
            "Run the training script first."
        )

    st.markdown("---")

    # FEATURE IMPORTANCE

    st.subheader("Important Churn Prediction Features")

    if IMPORTANCE_PATH.exists():

        importance_df = pd.read_csv(
            IMPORTANCE_PATH
        )

        if {
            "Feature",
            "Importance"
        }.issubset(importance_df.columns):

            top_features = (
                importance_df.head(10)
                .sort_values("Importance")
            )

            fig = px.bar(

                top_features,

                x="Importance",

                y="Feature",

                orientation="h",

                title="Top 10 Customer Churn Features"

            )

            fig.update_layout(
                height=500
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                importance_df.head(10),
                use_container_width=True
            )

    else:

        st.warning(
            "Feature importance file not found. "
            "Run the training script first."
        )

    st.markdown("---")

    # PDP AND SHAP IMAGES

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Partial Dependence Plot")

        pdp_path = (
            BASE_DIR / "artifacts" / "pdp_plots.png"
        )

        if pdp_path.exists():

            st.image(
                str(pdp_path),
                use_container_width=True
            )

        else:

            st.info(
                "PDP visualization is not available."
            )

    with col2:

        st.subheader("SHAP Summary Plot")

        shap_path = (
            BASE_DIR / "artifacts" / "shap_summary.png"
        )

        if shap_path.exists():

            st.image(
                str(shap_path),
                use_container_width=True
            )

        else:

            st.info(
                "SHAP visualization is not available."
            )


# ============================================================
# 13. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:gray;">

    Bank Customer Churn Prediction Dashboard

    <br>

    Powered by Python, Scikit-learn, Streamlit and Plotly

    </div>
    """,
    unsafe_allow_html=True
)
