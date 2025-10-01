import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from src.utils import save_model, load_model

st.title("🩺 Diabetes Prediction App")
st.write("Upload a CSV with health metrics to train the model and predict Diabetes with probability.")

# Step 1: Upload CSV
uploaded_file = st.file_uploader("Upload Diabetes Dataset", type=["csv"])

if uploaded_file is not None:
    try:
        # Load CSV
        data = pd.read_csv(uploaded_file)
        st.success("✅ Dataset uploaded successfully!")

        # Required columns
        required_cols = [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"
        ]

        if all(col in data.columns for col in required_cols):
            # Train model
            X = data[required_cols[:-1]]
            y = data["Outcome"]

            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X, y)
            save_model(model)

            st.success("✅ Model trained successfully!")

            # User Input for Prediction
            st.subheader("Enter Patient Details")
            pregnancies = st.number_input("Pregnancies", 0, 20, 1)
            glucose = st.number_input("Glucose", 0, 200, 120)
            bp = st.number_input("Blood Pressure", 0, 140, 70)
            skin = st.number_input("Skin Thickness", 0, 100, 20)
            insulin = st.number_input("Insulin", 0, 900, 80)
            bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
            dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
            age = st.number_input("Age", 1, 120, 30)

            if st.button("Predict Diabetes"):
                try:
                    input_data = np.array([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]])
                    prob = model.predict_proba(input_data)[0][1]  # Probability of Diabetes

                    if prob > 0.5:
                        st.error(f"⚠️ Patient is likely to have Diabetes (Probability: {prob:.2f})")
                    else:
                        st.success(f"✅ Patient is unlikely to have Diabetes (Probability: {prob:.2f})")
                except Exception as e:
                    st.error(f"Prediction Error: {e}")
        else:
            st.error(f"❌ CSV must have columns: {', '.join(required_cols)}")
    except Exception as e:
        st.error(f"Error reading file: {e}")
else:
    st.info("Please upload a Diabetes dataset to train the model.")
