import tkinter as tk
from tkinter import ttk, messagebox
import joblib
import pandas as pd

# Load model
model = joblib.load(r"C:\Shibi Chakaravarthy\Koushik ML\EmployeeAttrition\models\attrition_model.pkl")

FEATURE_ORDER = [
    'JobSatisfaction',
    'OverTime',
    'MaritalStatus',
    'TotalWorkingYears',
    'YearsAtCompany',
    'MonthlyIncome',
    'PercentSalaryHike'
]

def predict_attrition():
    try:
        user_input = {
            'JobSatisfaction': int(job_sat_var.get()),
            'OverTime': overtime_var.get(),
            'MaritalStatus': marital_var.get(),
            'TotalWorkingYears': float(total_years_var.get()),
            'YearsAtCompany': float(years_company_var.get()),
            'MonthlyIncome': float(income_var.get()),
            'PercentSalaryHike': float(hike_var.get())
        }
        input_df = pd.DataFrame([user_input], columns=FEATURE_ORDER)
        probability = model.predict_proba(input_df)[0][1]
        risk = f"Attrition Risk: {probability*100:.2f}%"
        if probability > 0.5:
            color = "red"
        elif probability > 0.2:
            color = "orange"
        else:
            color = "green"
        result_label.config(text=risk, fg=color)
    except Exception as e:
        messagebox.showerror("Error", str(e))

def reset_fields():
    for var in [income_var, total_years_var, years_company_var, hike_var]:
        var.set("")
    job_sat_var.set("3")
    overtime_var.set("No")
    marital_var.set("Single")
    result_label.config(text="Attrition Risk: --", fg="black")

# GUI
root = tk.Tk()
root.title("Employee Attrition Risk Predictor")
root.geometry("600x500")
root.configure(bg="#f0f0f0")

tk.Label(root, text="Employee Attrition Risk Calculator", font=("Helvetica", 16, "bold"), bg="#f0f0f0").pack(pady=10)
frame = tk.Frame(root, bg="#f0f0f0")
frame.pack(pady=10)

income_var = tk.StringVar(value="5000")
total_years_var = tk.StringVar(value="10")
years_company_var = tk.StringVar(value="3")
hike_var = tk.StringVar(value="15")
job_sat_var = tk.StringVar(value="3")
overtime_var = tk.StringVar(value="No")
marital_var = tk.StringVar(value="Married")

inputs = [
    ("Monthly Income ($)", income_var),
    ("Total Working Years", total_years_var),
    ("Years at Company", years_company_var),
    ("Percent Salary Hike", hike_var),
]

for label, var in inputs:
    row = tk.Frame(frame, bg="#f0f0f0")
    tk.Label(row, text=label, width=22, anchor='w', bg="#f0f0f0").pack(side=tk.LEFT)
    tk.Entry(row, textvariable=var, width=15).pack(side=tk.RIGHT)
    row.pack(pady=5, fill='x')

tk.Label(frame, text="Job Satisfaction (1–4):", bg="#f0f0f0").pack(pady=3)
ttk.Combobox(frame, textvariable=job_sat_var, values=[1,2,3,4], width=12).pack()

tk.Label(frame, text="OverTime:", bg="#f0f0f0").pack(pady=3)
ttk.Combobox(frame, textvariable=overtime_var, values=["Yes","No"], width=12).pack()

tk.Label(frame, text="Marital Status:", bg="#f0f0f0").pack(pady=3)
ttk.Combobox(frame, textvariable=marital_var, values=["Single","Married","Divorced"], width=12).pack()

tk.Button(root, text="Calculate Risk", command=predict_attrition,
          bg="#4CAF50", fg="white", font=("Helvetica", 12, "bold")).pack(pady=15)
tk.Button(root, text="Reset", command=reset_fields,
          bg="#f44336", fg="white", font=("Helvetica", 12, "bold")).pack(pady=5)

result_label = tk.Label(root, text="Attrition Risk: --", font=("Helvetica", 14, "bold"), bg="#f0f0f0")
result_label.pack(pady=10)

root.mainloop()
