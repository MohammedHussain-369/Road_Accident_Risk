import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("rf_model.pkl")

st.set_page_config(page_title="Road Accident Risk Prediction", layout="centered")

st.title("🚦 Road Accident Risk Level Prediction")
st.write("Enter zone details to predict accident risk level.")

# -------- Input Fields --------
traffic_volume = st.number_input("Traffic Volume", min_value=0, value=300)
zone_hazard_index = st.number_input("Zone Hazard Index", min_value=0.0, value=50.0)

weather = st.selectbox(
    "Weather Condition",
    options=["Clear", "Rainy", "Foggy", "Snowyy"]
)

road_type = st.selectbox(
    "Road Type",
    options=["Highway", "Intersection", "Residential", "Rural"]
)

lighting = st.selectbox(
    "Lighting Condition",
    options=["Dark", "Street Light", "Daylight"]
)

infrastructure = st.selectbox(
    "Infrastructure Quality",
    options=["Poor", "Average", "Good"]
)

previous_accidents = st.number_input(
    "Previous Accidents", min_value=0, value=1
)

# -------- Encoding (MUST MATCH TRAINING) --------
weather_map = {"Clear": 0, "Foggy": 1, "Rainy": 2, "Snowy": 3}
road_map = {"Highway": 0, "Intersection": 1, "Residential": 2, "Rural": 3}
lighting_map = {"Dark": 0, "Street Light": 1, "Daylight": 2}
infra_map = {"Average": 0, "Good": 1, "Poor": 2}

weather_enc = weather_map[weather]
road_enc = road_map[road_type]
lighting_enc = lighting_map[lighting]
infra_enc = infra_map[infrastructure]

# -------- Prediction --------
if st.button("Predict Risk Level"):
    input_data = np.array([[
        traffic_volume,
        zone_hazard_index,
        weather_enc,
        road_enc,
        lighting_enc,
        infra_enc,
        previous_accidents
    ]])

    prediction = model.predict(input_data)[0]

    risk_map = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}

    st.subheader("🔮 Prediction Result")
    st.success(f"Predicted Risk Level: **{risk_map[prediction]}**")
