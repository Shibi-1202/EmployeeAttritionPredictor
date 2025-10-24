import streamlit as st
import joblib
import pandas as pd
import os

# ====== Load Model ======
model_path = os.path.join(os.path.dirname(__file__), "../models/attrition_model.pkl")
model = joblib.load(model_path)

st.set_page_config(page_title="Employee Attrition Risk Predictor", page_icon="💼", layout="centered")

st.title("💼 Employee Attrition Risk Predictor")
st.markdown("Use this tool to estimate the likelihood that an employee might leave the company.")

# ====== Input Fields ======
with st.form("attrition_form"):
    col1, col2 = st.columns(2)
    with col1:
        job_satisfaction = st.slider("Job Satisfaction (1–4)", 1, 4, 3)
        total_work_years = st.number_input("Total Working Years", 0, 40, 10)
        monthly_income = st.number_input("Monthly Income ($)", 1000, 30000, 5000)
        overtime = st.selectbox("OverTime", ["Yes", "No"])
    with col2:
        years_at_company = st.number_input("Years at Company", 0, 40, 3)
        salary_hike = st.number_input("Percent Salary Hike", 0, 50, 15)
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])

    submitted = st.form_submit_button("Predict Risk")

# ====== Prediction ======
if submitted:
    inputs = pd.DataFrame([{
        "JobSatisfaction": job_satisfaction,
        "OverTime": overtime,
        "MaritalStatus": marital_status,
        "TotalWorkingYears": total_work_years,
        "YearsAtCompany": years_at_company,
        "MonthlyIncome": monthly_income,
        "PercentSalaryHike": salary_hike
    }])

    probability = model.predict_proba(inputs)[0][1]
    risk = probability * 100

    if risk > 50:
        color = "red"
        message = "⚠️ High Attrition Risk"
    elif risk > 20:
        color = "orange"
        message = "🟠 Moderate Attrition Risk"
    else:
        color = "green"
        message = "🟢 Low Attrition Risk"

    st.markdown("---")
    st.subheader("📊 Prediction Result")
    st.markdown(f"<h3 style='color:{color}'>{message}</h3>", unsafe_allow_html=True)
    st.progress(int(risk))
    st.metric(label="Attrition Risk Probability", value=f"{risk:.2f}%")
