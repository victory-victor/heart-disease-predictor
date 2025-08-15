import streamlit as st
import pandas as pd
import joblib

# Load saved model, scaler, and expected columns
model = joblib.load("LogisticRegression_heart.pkl")
scaler = joblib.load("scaler_heart.pkl")
expected_columns = joblib.load("columns_heart.pkl")

# Page setup
st.set_page_config(page_title="💓 Heart Disease Predictor", layout="centered")

st.markdown("<h1 style='text-align: center;'>💖 Heart Disease Risk Assessment</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>👨‍⚕️ Fill in your health details below to check your heart disease risk.</p>", unsafe_allow_html=True)
st.markdown("---")

# Form for input fields
with st.form("heart_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("🎂 Age", 18, 100, 40)
        sex = st.selectbox("🧬 Sex", ["M", "F"])
        chest_pain = st.selectbox("💢 Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
        resting_bp = st.number_input("🩺 Resting Blood Pressure (mm Hg)", 80, 200, 120)
        cholesterol = st.number_input("🧪 Cholesterol (mg/dL)", 100, 600, 200)

    with col2:
        fasting_bs = st.selectbox("🍬 Fasting Blood Sugar > 120 mg/dL", [0, 1])
        resting_ecg = st.selectbox("📊 Resting ECG Result", ["Normal", "ST", "LVH"])
        max_hr = st.slider("❤️ Max Heart Rate Achieved", 60, 220, 150)
        exercise_angina = st.selectbox("🏃‍♂️ Exercise-Induced Angina", ["Y", "N"])
        oldpeak = st.slider("📉 Oldpeak (ST Depression)", 0.0, 6.0, 1.0)
        st_slope = st.selectbox("🧭 ST Slope", ["Up", "Flat", "Down"])

    submitted = st.form_submit_button("🔍 Predict")

# After submission
if submitted:
    # Prepare the input data
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])

    # Fill missing columns with 0s
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]

    # Prediction
    prediction = model.predict(input_df)[0]

    st.markdown("---")
    
    if prediction == 1:
        st.markdown(
            """
            <div style='padding: 20px; background-color: #ffe6e6; color: #a94442;
                        border: 1px solid #f5c6cb; border-radius: 8px;'>
                <h3>⚠️ High Risk Detected</h3>
                <p>You may be at <strong>high risk</strong> of heart disease. Please consult a healthcare provider 🏥.</p>
            </div>
            """, unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div style='padding: 20px; background-color: #e6ffed; color: #2e7d32;
                        border: 1px solid #c3e6cb; border-radius: 8px;'>
                <h3>✅ Low Risk</h3>
                <p>Your results indicate a <strong>low risk</strong> of heart disease. Keep up the healthy lifestyle! 💪</p>
            </div>
            """, unsafe_allow_html=True
        )
