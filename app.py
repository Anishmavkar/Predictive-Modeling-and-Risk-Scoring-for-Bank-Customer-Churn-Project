from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bank Churn Risk Scoring", layout="wide")
ARTIFACT_DIR = Path("artifacts")

st.title("Bank Customer Churn — Risk Scoring & Simulator")

if not (ARTIFACT_DIR / "best_churn_model.joblib").exists():
    st.error("Run `python train_churn.py` first to generate model artifacts.")
    st.stop()

model = joblib.load(ARTIFACT_DIR / "best_churn_model.joblib")
metrics_df = pd.read_csv(ARTIFACT_DIR / "model_metrics.csv")
imp_df = pd.read_csv(ARTIFACT_DIR / "feature_importance.csv")
preds_df = pd.read_csv(ARTIFACT_DIR / "test_predictions.csv")


def build_customer_row(
    credit_score, geography, gender, age, tenure, balance,
    num_products, has_cr_card, is_active, estimated_salary
) -> pd.DataFrame:
    salary_safe = estimated_salary if estimated_salary > 0 else np.nan
    bal_to_sal = 0.0 if np.isnan(salary_safe) else balance / salary_safe
    row = {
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
    }
    return pd.DataFrame([row])


tab1, tab2, tab3, tab4 = st.tabs([
    "Risk Calculator",
    "What-If Simulator",
    "Probability Distribution",
    "Model & Feature Importance",
])

with tab1:
    st.subheader("Customer Churn Risk Calculator")
    c1, c2, c3 = st.columns(3)
    with c1:
        credit_score = st.slider("Credit Score", 350, 850, 650)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.slider("Age", 18, 92, 42)
    with c2:
        tenure = st.slider("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Account Balance", min_value=0.0, max_value=300000.0, value=75000.0, step=1000.0)
        estimated_salary = st.number_input("Estimated Salary", min_value=0.0, max_value=300000.0, value=90000.0, step=1000.0)
    with c3:
        num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
        has_cr_card = st.checkbox("Has Credit Card", value=True)
        is_active = st.checkbox("Is Active Member", value=True)
        threshold = st.slider("Decision Threshold", 0.1, 0.9, 0.5, 0.05)

    customer_df = build_customer_row(
        credit_score, geography, gender, age, tenure, balance,
        num_products, has_cr_card, is_active, estimated_salary
    )
    prob = float(model.predict_proba(customer_df)[:, 1][0])
    flag = int(prob >= threshold)
    tier = "High Risk" if prob >= 0.7 else ("Medium Risk" if prob >= threshold else "Low Risk")

    m1, m2, m3 = st.columns(3)
    m1.metric("Churn Probability", f"{prob:.2%}")
    m2.metric("Binary Flag", "Churn (1)" if flag else "Retain (0)")
    m3.metric("Risk Tier", tier)

with tab2:
    st.subheader("What-If Engagement & Product Simulator")
    base_prob = float(model.predict_proba(customer_df)[:, 1][0])
    s1, s2, s3 = st.columns(3)
    sim_active = s1.checkbox("Simulated Active Member", value=True)
    sim_products = s2.selectbox("Simulated Products", [1, 2, 3, 4], index=1)
    sim_balance = s3.slider("Simulated Balance", 0.0, 250000.0, float(balance), 5000.0)

    sim_df = build_customer_row(
        credit_score, geography, gender, age, tenure, sim_balance,
        sim_products, has_cr_card, sim_active, estimated_salary
    )
    sim_prob = float(model.predict_proba(sim_df)[:, 1][0])
    delta = sim_prob - base_prob

    st.metric("Simulated Churn Probability", f"{sim_prob:.2%}", delta=f"{delta:+.2%}", delta_color="inverse")

with tab3:
    st.subheader("Test Set Churn Probability Distribution")
    hist_values, bin_edges = np.histogram(preds_df["ChurnProb"], bins=20, range=(0, 1))
    hist_df = pd.DataFrame({"Count": hist_values}, index=[f"{bin_edges[i]:.2f}" for i in range(20)])
    st.bar_chart(hist_df)
    st.caption(f"Mean predicted churn probability: {preds_df['ChurnProb'].mean():.2%}")

with tab4:
    st.subheader("Model Comparison")
    st.dataframe(metrics_df, use_container_width=True)

    st.subheader("Top Feature Drivers")
    st.bar_chart(imp_df.head(12).set_index("Feature"))

    for img_name, caption in [
        ("roc_curves.png", "ROC Curves"),
        ("pdp_plots.png", "Partial Dependence Plots"),
        ("shap_summary.png", "SHAP Summary Plot"),
    ]:
        img_path = ARTIFACT_DIR / img_name
        if img_path.exists():
            st.image(str(img_path), caption=caption, use_container_width=True)