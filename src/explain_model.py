import joblib, shap, pandas as pd, matplotlib.pyplot as plt

model = joblib.load("../models/attrition_model.pkl")
X = pd.read_csv("../data/WA_Fn-UseC_-HR-Employee-Attrition.csv")
X['Attrition'] = X['Attrition'].map({'Yes': 1, 'No': 0})
features = [
    'JobSatisfaction', 'OverTime', 'MaritalStatus',
    'TotalWorkingYears', 'YearsAtCompany', 'MonthlyIncome', 'PercentSalaryHike'
]
X = X[features]
explainer = shap.Explainer(model.named_steps['clf'])
shap_values = explainer(X)
shap.summary_plot(shap_values, X)
plt.savefig("../analytics/shap_summary.png")
print("✅ SHAP summary saved in analytics/")
