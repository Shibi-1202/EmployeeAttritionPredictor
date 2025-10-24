import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ===== Load Data =====
data = pd.read_csv(r"C:\Shibi Chakaravarthy\Koushik ML\EmployeeAttrition\data\WA_Fn-UseC_-HR-Employee-Attrition.csv")
data['Attrition'] = data['Attrition'].map({'Yes': 1, 'No': 0})

features = [
    'JobSatisfaction', 'OverTime', 'MaritalStatus',
    'TotalWorkingYears', 'YearsAtCompany', 'MonthlyIncome', 'PercentSalaryHike'
]
target = 'Attrition'
X = data[features]
y = data[target]

# ===== Split =====
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ===== Preprocessing =====
categorical = ['OverTime', 'MaritalStatus']
numerical = ['TotalWorkingYears', 'YearsAtCompany', 'MonthlyIncome', 'PercentSalaryHike']
ordinal = ['JobSatisfaction']

preprocessor = ColumnTransformer([
    ('num', StandardScaler(), numerical),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical),
    ('ord', 'passthrough', ordinal)
])

# ===== Pipeline + Tuning =====
smote = SMOTE(random_state=42)
pipe = ImbPipeline([
    ('preprocessor', preprocessor),
    ('smote', smote),
    ('clf', RandomForestClassifier(random_state=42))
])

param_grid = {
    'clf__n_estimators': [100, 200],
    'clf__max_depth': [None, 10, 20]
}

grid = GridSearchCV(pipe, param_grid, cv=3, scoring='f1', n_jobs=1)
grid.fit(X_train, y_train)
best_model = grid.best_estimator_

accuracy = best_model.score(X_test, y_test)
print(f"✅ Training Complete | Accuracy: {accuracy*100:.2f}%")

# ===== Save Model =====
joblib.dump(best_model, r"C:\Shibi Chakaravarthy\Koushik ML\EmployeeAttrition\models\attrition_model.pkl")
print("💾 Model saved at: models/attrition_model.pkl")

# ===== Feature Importance =====
clf = best_model.named_steps['clf']
importances = clf.feature_importances_
encoded_feats = numerical + list(best_model.named_steps['preprocessor']
                                 .transformers_[1][1]
                                 .get_feature_names_out(categorical)) + ordinal

fi = pd.DataFrame({'Feature': encoded_feats, 'Importance': importances}).sort_values('Importance', ascending=False)
plt.figure(figsize=(8,6))
sns.barplot(x='Importance', y='Feature', data=fi)
plt.title("Feature Importance - Employee Attrition")
plt.tight_layout()
plt.savefig(r"C:\Shibi Chakaravarthy\Koushik ML\EmployeeAttrition\analytics\feature_importance.png")
print("📊 Feature importance chart saved in analytics/")
