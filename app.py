# app.py
import streamlit as st
import pandas as pd
import joblib

# Page config
st.set_page_config(page_title="Titanic Survival Predictor", layout="centered")

# ---------------------------
# 1) Load model & encoders
# ---------------------------
model = joblib.load("model.pkl")
encoders = joblib.load("encoders.pkl")  # dict of LabelEncoders

# ---------------------------
# 2) App title
# ---------------------------
st.title("🚢 Titanic Survival Predictor (Decision Tree)")
st.write("Enter passenger details to predict survival on the Titanic.")

# ---------------------------
# 3) User inputs
# ---------------------------
sex_options = encoders["Sex"].classes_.tolist()
embarked_options = encoders["Embarked"].classes_.tolist()

pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3], index=2)
sex = st.selectbox("Sex", sex_options, index=sex_options.index("male") if "male" in sex_options else 0)
age = st.number_input("Age", min_value=0.0, max_value=120.0, value=25.0, step=1.0)
sibsp = st.number_input("Siblings / Spouses aboard", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents / Children aboard", min_value=0, max_value=10, value=0)
fare = st.number_input("Fare", min_value=0.0, max_value=1000.0, value=32.0)
embarked = st.selectbox("Port of Embarkation", embarked_options, index=embarked_options.index("S") if "S" in embarked_options else 0)

# ---------------------------
# 4) Prediction
# ---------------------------
if st.button("Predict"):
    # Encode categorical inputs
    sex_enc = encoders["Sex"].transform([sex])[0]
    embarked_enc = encoders["Embarked"].transform([embarked])[0]

    input_df = pd.DataFrame([{
        "Pclass": pclass,
        "Sex": sex_enc,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Embarked": embarked_enc
    }])

    # Make prediction
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0]
    conf = proba[pred]

    # Display result
    if pred == 1:
        st.success(f"Prediction: Survived 🎉 (Confidence: {conf:.2f})")
    else:
        st.error(f"Prediction: Did NOT survive ❌ (Confidence: {conf:.2f})")
