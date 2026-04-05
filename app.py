import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load model and scaler
model = pickle.load(open('diabetes_prediction.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

st.title("🩺 Diabetes Prediction Web App")

st.write("Enter patient details to check diabetes risk.")

Pregnancies = st.number_input("Pregnancies")
Glucose = st.number_input("Glucose Level")
BloodPressure = st.number_input("Blood Pressure")
SkinThickness = st.number_input("Skin Thickness")
Insulin = st.number_input("Insulin Level")
BMI = st.number_input("BMI")
DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function")
Age = st.number_input("Age")

if st.button("Predict Diabetes"):

    data = [[Pregnancies,Glucose,BloodPressure,SkinThickness,
             Insulin,BMI,DiabetesPedigreeFunction,Age]]

    columns = [
    'Pregnancies','Glucose','BloodPressure','SkinThickness',
    'Insulin','BMI','DiabetesPedigreeFunction','Age'
    ]

    df = pd.DataFrame(data, columns=columns)

    scaled = scaler.transform(df)
    prediction = model.predict(scaled)

    if prediction[0] == 1:
        st.error("⚠️ Diabetes Detected")
    else:
        st.success("✅ No Diabetes Detected")