import os
import joblib
import numpy as np
import pandas as pd
import io
from flask import Flask, request, jsonify, render_template, send_file
from sklearn.preprocessing import StandardScaler

app = Flask(__name__, template_folder='.', static_folder='.')

# ── Load model once at startup ────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, 'employee_attrition_model.pkl'))

# Exact column order that the model was trained on (from emploatt_short_1.py)
SCALE_COLS = ['Age', 'Monthly Income', 'Percent Salary Hike',
              'average_montly_hours', 'last_evaluation', 'number_project']

# We re-fit the scaler from the same CSVs so numeric columns are scaled the same way
def _build_scaler():
    df = pd.merge(
        pd.read_csv(os.path.join(BASE_DIR, 'hr_attrition data.csv')),
        pd.read_csv(os.path.join(BASE_DIR, 'hr_new_data.csv')),
        left_on='Employee No.', right_on='emp_id'
    )
    keep_cols = ['Gender', 'Education', 'Education Field', 'Job Role', 'Department',
                 'Work Location', 'Attrition', 'Age', 'Avg. Satisfaction Score',
                 'Environment Satisfaction', 'Job Involvement', 'Job Satisfaction',
                 'Monthly Income', 'Percent Salary Hike', 'Performance Rating',
                 'Relationship Satisfaction', 'Work Life Balance', 'last_evaluation',
                 'number_project', 'average_montly_hours', 'Work_accident', 'promotion_last_5years']
    df = df[keep_cols].dropna()
    scaler = StandardScaler()
    scaler.fit(df[SCALE_COLS])
    return scaler

scaler = _build_scaler()

# Exact feature order extracted from model.feature_names_in_
EXPECTED_COLS = [
    'Age', 'Avg. Satisfaction Score', 'Environment Satisfaction', 'Job Involvement',
    'Job Satisfaction', 'Monthly Income', 'Percent Salary Hike', 'Performance Rating',
    'Relationship Satisfaction', 'Work Life Balance', 'last_evaluation',
    'number_project', 'average_montly_hours', 'Work_accident', 'promotion_last_5years',
    'Gender_Male',
    "Education_Bachelor's Degree", 'Education_Doctoral Degree',
    'Education_High School', "Education_Master's Degree",
    'Education Field_Life Sciences', 'Education Field_Marketing',
    'Education Field_Medical', 'Education Field_Other',
    'Education Field_Technical Degree',
    'Job Role_Human Resources', 'Job Role_Laboratory Technician',
    'Job Role_Manager', 'Job Role_Manufacturing Director',
    'Job Role_Research Director', 'Job Role_Research Scientist',
    'Job Role_Sales Executive', 'Job Role_Sales Representative',
    'Department_R & D', 'Department_Sales',
    'Work Location_Delhi', 'Work Location_Hydrabad',
    'Work Location_Mumbai', 'Work Location_Noida', 'Work Location_Pune',
]

def build_feature_row(data: dict) -> pd.DataFrame:
    """Build a single-row DataFrame with exact columns the model expects."""
    row = {col: 0 for col in EXPECTED_COLS}

    # Numeric fields (will be scaled)
    row['Age'] = float(data.get('Age', 30))
    row['Monthly Income'] = float(data.get('Monthly Income', 50000))
    row['Percent Salary Hike'] = float(data.get('Percent Salary Hike', 10))
    row['average_montly_hours'] = float(data.get('average_montly_hours', 200))
    row['last_evaluation'] = float(data.get('last_evaluation', 0.75))
    row['number_project'] = float(data.get('number_project', 3))

    # Rating / ordinal fields
    row['Avg. Satisfaction Score'] = float(data.get('Avg. Satisfaction Score', 3.5))
    row['Environment Satisfaction'] = int(data.get('Environment Satisfaction', 3))
    row['Job Involvement'] = int(data.get('Job Involvement', 3))
    row['Job Satisfaction'] = int(data.get('Job Satisfaction', 3))
    row['Performance Rating'] = int(data.get('Performance Rating', 3))
    row['Relationship Satisfaction'] = int(data.get('Relationship Satisfaction', 3))
    row['Work Life Balance'] = int(data.get('Work Life Balance', 3))
    row['Work_accident'] = int(data.get('Work_accident', 0))
    row['promotion_last_5years'] = int(data.get('promotion_last_5years', 0))

    # One-hot: Gender (base = Female)
    if data.get('Gender') == 'Male':
        row['Gender_Male'] = 1

    # One-hot: Education (base = Below College)
    edu_map = {
        "Bachelor's Degree": "Education_Bachelor's Degree",
        "Doctoral Degree": "Education_Doctoral Degree",
        "High School": "Education_High School",
        "Master's Degree": "Education_Master's Degree",
    }
    if data.get('Education') in edu_map:
        row[edu_map[data['Education']]] = 1

    # One-hot: Education Field (base = Human Resources)
    ef_map = {
        'Life Sciences': 'Education Field_Life Sciences',
        'Marketing': 'Education Field_Marketing',
        'Medical': 'Education Field_Medical',
        'Other': 'Education Field_Other',
        'Technical Degree': 'Education Field_Technical Degree',
    }
    if data.get('Education Field') in ef_map:
        row[ef_map[data['Education Field']]] = 1

    # One-hot: Job Role (base = Healthcare Representative)
    jr_map = {
        'Human Resources': 'Job Role_Human Resources',
        'Laboratory Technician': 'Job Role_Laboratory Technician',
        'Manager': 'Job Role_Manager',
        'Manufacturing Director': 'Job Role_Manufacturing Director',
        'Research Director': 'Job Role_Research Director',
        'Research Scientist': 'Job Role_Research Scientist',
        'Sales Executive': 'Job Role_Sales Executive',
        'Sales Representative': 'Job Role_Sales Representative',
    }
    if data.get('Job Role') in jr_map:
        row[jr_map[data['Job Role']]] = 1

    # One-hot: Department (base = Human Resources)
    dept_map = {
        'R & D': 'Department_R & D',
        'Sales': 'Department_Sales',
    }
    if data.get('Department') in dept_map:
        row[dept_map[data['Department']]] = 1

    # One-hot: Work Location (base = Bangalore)
    wl_map = {
        'Delhi': 'Work Location_Delhi',
        'Hyderabad': 'Work Location_Hydrabad',
        'Mumbai': 'Work Location_Mumbai',
        'Noida': 'Work Location_Noida',
        'Pune': 'Work Location_Pune',
    }
    if data.get('Work Location') in wl_map:
        row[wl_map[data['Work Location']]] = 1

    df_row = pd.DataFrame([row], columns=EXPECTED_COLS)

    # Scale numeric cols
    df_row[SCALE_COLS] = scaler.transform(df_row[SCALE_COLS])

    return df_row


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health')
def health():
    return jsonify({'status': 'ok'})


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        features = build_feature_row(data)
        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features)[0][1])
        return jsonify({
            'prediction': prediction,
            'probability': round(probability, 4),
            'label': 'At Risk of Leaving' if prediction == 1 else 'Likely to Stay'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/upload-dataset', methods=['POST'])
def upload_dataset():
    """Accept a CSV upload, run bulk predictions, return JSON results."""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        f = request.files['file']
        if not f.filename.lower().endswith('.csv'):
            return jsonify({'error': 'Only CSV files are supported'}), 400

        df = pd.read_csv(f)

        # Build features for each row
        rows = []
        for _, row in df.iterrows():
            rows.append(build_feature_row(row.to_dict()))

        features_df = pd.concat(rows, ignore_index=True)
        predictions  = model.predict(features_df).tolist()
        probabilities = model.predict_proba(features_df)[:, 1].tolist()

        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            rec = {
                'row': i + 1,
                'prediction': int(pred),
                'probability': round(float(prob), 4),
                'label': 'At Risk of Leaving' if pred == 1 else 'Likely to Stay',
            }
            # Attach useful display columns if present in uploaded CSV
            for col in ['Employee No.', 'emp_id', 'Age', 'Department', 'Job Role', 'Monthly Income']:
                if col in df.columns:
                    rec[col] = str(df.iloc[i][col])
            results.append(rec)

        at_risk  = sum(1 for r in results if r['prediction'] == 1)
        stay     = len(results) - at_risk

        return jsonify({
            'total': len(results),
            'at_risk': at_risk,
            'likely_stay': stay,
            'results': results
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


@app.route('/download-results', methods=['POST'])
def download_results():
    """Accept JSON results and return them as a downloadable CSV."""
    try:
        data = request.get_json(force=True)
        results = data.get('results', [])
        df = pd.DataFrame(results)
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        buf.seek(0)
        return send_file(
            io.BytesIO(buf.read().encode()),
            mimetype='text/csv',
            as_attachment=True,
            download_name='attrition_predictions.csv'
        )
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, port=5000)

