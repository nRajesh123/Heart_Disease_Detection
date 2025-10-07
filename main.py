import streamlit as st
import pandas as pd
import numpy as np
import joblib


model = joblib.load('app/Heart__Disease_Detection.keras')

# Define feature names (same order used during training)
feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
                 'restecg', 'thalach', 'exang', 'oldpeak', 'slope',
                 'ca', 'thal']

# -----------------------------
# STREAMLIT APP
# -----------------------------
st.set_page_config(page_title="💓 Heart Disease Prediction", layout="centered")

st.title("💓 Heart Disease Prediction App")
st.markdown("Enter the patient details below to predict heart disease risk:")

# Input fields

def get_int_input(label, default=0):
    val = st.text_input(label, value=str(default))
    try:
        return int(val)
    except ValueError:
        st.warning(f"Please enter a valid integer for {label}")
        return default

def get_float_input(label, default=0.0):
    val = st.text_input(label, value=str(default))
    try:
        return float(val)
    except ValueError:
        st.warning(f"Please enter a valid number for {label}")
        return default

# Input fields
age = get_int_input("Age", 41)
sex = get_int_input("Sex (0 = Female, 1 = Male)", 0)
cp = get_int_input("Chest Pain Type (0–3)", 1)
trestbps = get_int_input("Resting Blood Pressure (mm Hg)", 130)
chol = get_int_input("Serum Cholesterol (mg/dl)", 204)
fbs = get_int_input("Fasting Blood Sugar > 120 mg/dl (0 = No, 1 = Yes)", 0)
restecg = get_int_input("Resting ECG Results (0–2)", 0)
thalach = get_int_input("Maximum Heart Rate Achieved", 172)
exang = get_int_input("Exercise Induced Angina (0 = No, 1 = Yes)", 0)
oldpeak = get_float_input("ST Depression (Oldpeak)", 1.4)
slope = get_int_input("Slope of Peak Exercise ST Segment (0–2)", 2)
ca = get_int_input("Number of Major Vessels (0–3)", 0)
thal = get_int_input("Thalassemia (1–3)", 2)

# Prepare input data for prediction
input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs,
                            restecg, thalach, exang, oldpeak,
                            slope, ca, thal]], columns=feature_names)

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("🔍 Predict Heart Disease"):
    prediction = model.predict(input_data)[0]
    if prediction == 0:
        st.success("✅ The person does **NOT** have heart disease.")
    else:
        st.error("⚠️ The person **HAS** heart disease.")

st.markdown("---")
st.caption("Model: Logistic Regression | Developed by Rajesh N | Dataset: Heart Disease UCI")
