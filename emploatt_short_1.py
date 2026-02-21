import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
import joblib

# ── 1. Load & Merge ──────────────────────────────────────────────────────────
df = pd.merge(
    pd.read_csv('HR_Attrition Data.csv'),
    pd.read_csv('HR_New_data.csv'),
    left_on='Employee No.', right_on='emp_id'
)

# ── 2. Feature Selection & Cleaning ─────────────────────────────────────────
keep_cols = ['Gender', 'Education', 'Education Field', 'Job Role', 'Department',
             'Work Location', 'Attrition', 'Age', 'Avg. Satisfaction Score',
             'Environment Satisfaction', 'Job Involvement', 'Job Satisfaction',
             'Monthly Income', 'Percent Salary Hike', 'Performance Rating',
             'Relationship Satisfaction', 'Work Life Balance', 'last_evaluation',
             'number_project', 'average_montly_hours', 'Work_accident', 'promotion_last_5years']

df = df[keep_cols].dropna()
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

# ── 4. Encode & Scale ────────────────────────────────────────────────────────
df = pd.get_dummies(df, columns=['Gender', 'Education', 'Education Field',
                                  'Job Role', 'Department', 'Work Location'], drop_first=True)

scale_cols = ['Age', 'Monthly Income', 'Percent Salary Hike', 'average_montly_hours',
              'last_evaluation', 'number_project']
df[scale_cols] = StandardScaler().fit_transform(df[scale_cols])

# ── 5. Train ─────────────────────────────────────────────────────────────────
X, y = df.drop(columns='Attrition'), df['Attrition']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = RandomForestClassifier(random_state=42).fit(X_train, y_train)

# ── 6. Evaluate ───────────────────────────────────────────────────────────────
y_pred = model.predict(X_test)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy :", accuracy_score(y_test, y_pred))
print("ROC-AUC  :", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
print(classification_report(y_test, y_pred))

# ── 7. Save / Load ───────────────────────────────────────────────────────────
joblib.dump(model, 'employee_attrition_model.pkl')
loaded_model = joblib.load('employee_attrition_model.pkl')

# ── 8. Predict New Employees ──────────────────────────────────────────────────
new_data = pd.DataFrame({
    'Age': [28, 35, 40, 50, 25],
    'Avg. Satisfaction Score': [3.5, 4.2, 3.0, 4.0, 3.8],
    'Environment Satisfaction': [3, 4, 2, 4, 3],
    'Job Involvement': [3, 3, 4, 3, 2],
    'Job Satisfaction': [4, 3, 3, 2, 4],
    'Monthly Income': [45000, 60000, 85000, 70000, 50000],
    'Percent Salary Hike': [15, 12, 10, 8, 13],
    'Performance Rating': [3, 4, 3, 3, 4],
    'Relationship Satisfaction': [3, 2, 4, 3, 2],
    'Work Life Balance': [3, 4, 2, 3, 4],
    'last_evaluation': [0.78, 0.85, 0.65, 0.88, 0.75],
    'number_project': [4, 3, 5, 2, 3],
    'average_montly_hours': [210, 180, 220, 160, 200],
    'Work_accident': [0, 0, 1, 0, 0],
    'promotion_last_5years': [0, 1, 0, 0, 0],
    'Gender_Male': [1, 0, 1, 0, 1],
    "Education_Bachelor's Degree": [1, 0, 0, 1, 1],
    'Education_Doctoral Degree': [0, 0, 1, 0, 0],
    'Education_High School': [0, 1, 0, 0, 0],
    "Education_Master's Degree": [0, 1, 0, 0, 0],
    'Education Field_Life Sciences': [0, 1, 0, 1, 1],
    'Education Field_Marketing': [0, 0, 1, 0, 0],
    'Education Field_Medical': [1, 0, 0, 0, 1],
    'Education Field_Other': [0, 0, 1, 0, 0],
    'Education Field_Technical Degree': [0, 1, 0, 1, 0],
    'Job Role_Human Resources': [0, 1, 0, 0, 0],
    'Job Role_Laboratory Technician': [0, 0, 1, 0, 1],
    'Job Role_Manager': [1, 0, 0, 1, 0],
    'Job Role_Manufacturing Director': [0, 1, 0, 0, 0],
    'Job Role_Research Director': [0, 0, 1, 0, 0],
    'Job Role_Research Scientist': [0, 0, 0, 1, 0],
    'Job Role_Sales Executive': [1, 0, 0, 0, 1],
    'Job Role_Sales Representative': [0, 1, 0, 1, 0],
    'Department_R & D': [1, 0, 0, 0, 1],
    'Department_Sales': [0, 1, 0, 1, 0],
    'Work Location_Delhi': [0, 0, 1, 0, 0],
    'Work Location_Hydrabad': [1, 0, 0, 1, 1],
    'Work Location_Mumbai': [0, 1, 0, 0, 0],
    'Work Location_Noida': [0, 0, 1, 0, 0],
    'Work Location_Pune': [0, 1, 0, 1, 0],
})

new_data['Predicted_Attrition'] = loaded_model.predict(new_data)
print(new_data[['Age', 'Monthly Income', 'Predicted_Attrition']])
