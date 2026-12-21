from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bank Churn Risk Scoring", layout="wide")
ARTIFACT_DIR = Path("artifacts")

st.title("Bank Customer Churn — Risk Scoring & Simulator")

required_files = [
    ARTIFACT_DIR / "best_churn_model.joblib",
    ARTIFACT_DIR / "model_metrics.csv",
    ARTIFACT_DIR / "feature_importance.csv",
    ARTIFACT_DIR / "test_predictions.csv",
]
if not all(p.exists() for p in required_files):
    st.error("Artifacts missing. Run `python clean_data.py` and `python train_churn.py` first.")
    st.stop()

model = joblib.load(ARTIFACT_DIR / "best_churn_model.joblib")
metrics_df = pd.read_csv(ARTIFACT_DIR / "model_metrics.csv")
imp_df = pd.read_csv(ARTIFACT_DIR / "feature_importance.csv")
preds_df = pd.read_csv(ARTIFACT_DIR / "test_predictions.csv")


def make_customer_df(
    year: int,
    customer_id: int,
    surname: str,
    credit_score: int,
    geography: str,
    gender: str,
    age: int,
    tenure: int,
    balance: float,
    num_products: int,
    has_cr_card: bool,
    is_active: bool,
    estimated_salary: float,
) -> pd.DataFrame:
    bal_to_sal = 0.0 if estimated_salary <= 0 else balance / estimated_salary
    return pd.DataFrame([{
        "Year": int(year),
        "CustomerId": int(customer_id),
        "Surname": surname.strip() or "Unknown",
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": int(has_cr_card),
        "IsActiveMember": int(is_active),
        "EstimatedSalary": estimated_salary,
        "BalanceToSalary": bal_to_sal,
        "ProductDensity": num_products / (tenure + 1.0),
        "EngagementProduct": int(is_active) * num_products,
        "AgeTenure": age * tenure,
    }])


with st.sidebar:
    st.header("Customer Profile")
    year = st.number_input("Year", min_value=2000, max_value=2100, value=2025, step=1)
    customer_id = st.number_input("Customer ID", min_value=1, max_value=999999999, value=15634602, step=1)
    surname = st.text_input("Surname", value="Hargrave")
    credit_score = st.slider("Credit Score", 350, 850, 650)
    geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Female", "Male"])
    age = st.slider("Age", 18, 92, 42)
    tenure = st.slider("Tenure (years)", 0, 10, 5)
    balance = st.number_input("Balance", min_value=0.0, max_value=300000.0, value=75000.0, step=1000.0)
    estimated_salary = st.number_input(
        "Estimated Salary", min_value=0.0, max_value=300000.0, value=90000.0, step=1000.0
    )
    num_products = st.selectbox("Number of Products", [1, 2, 3, 4], index=0)
    has_cr_card = st.checkbox("Has Credit Card", value=True)
    is_active = st.checkbox("Is Active Member", value=True)
    threshold = st.slider("Churn Threshold", 0.10, 0.90, 0.50, 0.05)

base_df = make_customer_df(
    year, customer_id, surname, credit_score, geography, gender, age, tenure,
    balance, num_products, has_cr_card, is_active, estimated_salary,
)
base_prob = float(model.predict_proba(base_df)[:, 1][0])
base_flag = int(base_prob >= threshold)
risk_tier = "High Risk" if base_prob >= 0.70 else ("Medium Risk" if base_prob >= threshold else "Low Risk")

tab1, tab2, tab3, tab4 = st.tabs([
    "Risk Calculator",
    "What-If Simulator",
    "Probability Distribution",
    "Model & Explainability",
])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Churn Probability", f"{base_prob:.2%}")
    c2.metric("Binary Flag", "Churn (1)" if base_flag else "Retain (0)")
    c3.metric("Risk Tier", risk_tier)

with tab2:
    s1, s2, s3 = st.columns(3)
    sim_active = s1.checkbox("Simulated Active Member", value=True)
    sim_products = s2.selectbox("Simulated Products", [1, 2, 3, 4], index=1)
    sim_balance = s3.slider("Simulated Balance", 0.0, 250000.0, float(balance), 5000.0)

    sim_df = make_customer_df(
        year, customer_id, surname, credit_score, geography, gender, age, tenure,
        sim_balance, sim_products, has_cr_card, sim_active, estimated_salary,
    )
    sim_prob = float(model.predict_proba(sim_df)[:, 1][0])
    st.metric(
        "Simulated Churn Probability",
        f"{sim_prob:.2%}",
        delta=f"{sim_prob - base_prob:+.2%}",
        delta_color="inverse",
    )

with tab3:
    counts, edges = np.histogram(preds_df["ChurnProb"], bins=20, range=(0.0, 1.0))
    hist_df = pd.DataFrame(
        {"Customers": counts},
        index=[f"{edges[i]:.2f}-{edges[i+1]:.2f}" for i in range(20)],
    )
    st.bar_chart(hist_df)
    st.caption(f"Test mean predicted churn probability: {preds_df['ChurnProb'].mean():.2%}")

with tab4:
    st.subheader("Model Metrics")
    st.dataframe(metrics_df, use_container_width=True)

    st.subheader("Top Feature Drivers")
    st.bar_chart(imp_df.head(12).set_index("Feature"))

    for filename, caption in [
        ("roc_curves.png", "ROC Curve Comparison"),
        ("pdp_plots.png", "Partial Dependence Plots"),
        ("shap_summary.png", "SHAP Summary Plot"),
    ]:
        path = ARTIFACT_DIR / filename
        if path.exists():
            st.image(str(path), caption=caption, use_container_width=True)
