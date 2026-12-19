
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("random_forest.pkl")

# Page configuration
st.set_page_config(
    page_title="Random Forest Prediction",
    page_icon="🌳",
    layout="centered"
)

st.title("🌳 Random Forest Prediction System")
st.write("Enter the resource consumption details below.")

# Input fields
electricity = st.number_input(
    "Electricity Units",
    min_value=0,
    value=450
)

water = st.number_input(
    "Water Consumption (Litres)",
    min_value=0,
    value=230
)

students = st.number_input(
    "Number of Students",
    min_value=0,
    value=140
)

# Prediction button
if st.button("Predict Consumption"):

    input_data = pd.DataFrame({
        "electricity_units": [electricity],
        "water_litres": [water],
        "student_count": [students]
    })

    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Abnormal Consumption Detected!")
    else:
        st.success("Normal Consumption")

    # Show probability if supported
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]
        st.write(
            "Abnormal Consumption Probability:",
            f"{probabilities[list(model.classes_).index(1)] * 100:.2f}%"
        )
