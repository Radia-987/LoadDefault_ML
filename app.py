# app.py

import streamlit as st
import pandas as pd
import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

# --- Load model, features, threshold ---
xgb = joblib.load('data/xgb_model.pkl')
feature_names = joblib.load('data/feature_names.pkl')
best_threshold = joblib.load('data/threshold.pkl')
explainer = shap.TreeExplainer(xgb)

st.set_page_config(page_title="Credit Default Risk Predictor", layout="wide")
st.title("Explainable Credit Default Risk Predictor")
st.caption("Predicts loan default probability and explains the top contributing factors. Pakistan banking context.")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Personal Details")
    age = st.slider("Age", 18, 109, 45)
    monthly_income = st.number_input(
        "Monthly Income (USD)",
        min_value=0, max_value=50000, value=5400, step=100
    )
    num_dependents = st.slider("Number of Dependents", 0, 10, 0)
    debt_ratio = st.slider(
        "Debt Ratio (monthly debt / monthly income)",
        min_value=0.0, max_value=10.0, value=0.3, step=0.01
    )

with col2:
    st.subheader("Credit Behaviour")
    revolving_util = st.slider(
        "Credit Utilization (0 = unused, 1 = maxed out)",
        min_value=0.0, max_value=1.0, value=0.3, step=0.01
    )
    open_credit_lines = st.slider("Open Credit Lines / Loans", 0, 30, 5)
    real_estate_loans = st.slider("Real Estate Loans", 0, 10, 1)

    st.subheader("Late Payment History (last 2 years)")
    times_30_59 = st.slider("Times 30–59 days late", 0, 10, 0)
    times_60_89 = st.slider("Times 60–89 days late", 0, 10, 0)
    times_90_plus = st.slider("Times 90+ days late", 0, 10, 0)

st.markdown("---")

if st.button("Predict Default Risk", type="primary"):

    input_data = pd.DataFrame([[
        revolving_util,
        age,
        times_30_59,
        debt_ratio,
        monthly_income,
        open_credit_lines,
        times_90_plus,
        real_estate_loans,
        times_60_89,
        num_dependents
    ]], columns=feature_names)

    prob = xgb.predict_proba(input_data)[0, 1]
    shap_vals = explainer(input_data)

    # --- Metrics row ---
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Default Probability", f"{prob:.1%}")
    with c2:
        st.metric("Decision Threshold", f"{best_threshold:.2f}")
    with c3:
        st.metric("Model", "XGBoost (AUC 0.843)")

    # --- Risk level using saved threshold ---
    if prob < best_threshold * 0.5:
        st.success("Risk Level: LOW — Applicant is unlikely to default.")
    elif prob < best_threshold:
        st.warning("Risk Level: MEDIUM — Review manually before approving.")
    else:
        st.error("Risk Level: HIGH — Model flags this applicant as likely to default.")

    st.markdown("### Why this prediction?")
    st.caption("Red bars pushed risk UP. Blue bars pushed risk DOWN. Length = how much impact.")

    fig, ax = plt.subplots(figsize=(10, 4))
    shap.plots.waterfall(shap_vals[0], show=False)
    st.pyplot(fig)
    plt.close()

    # --- Top 3 factors in plain English ---
    sv = shap_vals.values[0]
    top_idx = np.argsort(np.abs(sv))[::-1][:3]
    st.markdown("**Top 3 factors for this applicant:**")
    for i in top_idx:
        direction = "increased" if sv[i] > 0 else "decreased"
        st.write(f"- **{feature_names[i]}** = `{input_data.iloc[0, i]:.2f}` → {direction} default risk (SHAP: `{sv[i]:+.3f}`)")

    st.markdown("---")
    st.caption(f"Model threshold: {best_threshold:.2f} — probabilities above this are classified as default.")