import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Set page title and favicon
st.set_page_config(
    page_title="Zomato Delivery AI",
    page_icon="🍔",
    layout="centered"
)

# Load the models and feature columns
@st.cache_resource
def load_artifacts():
    eta_model = joblib.load('eta_model.pkl')
    late_model = joblib.load('late_model.pkl')
    feature_columns = joblib.load('feature_columns.pkl')
    return eta_model, late_model, feature_columns

try:
    eta_model, late_model, feature_columns = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    artifacts_loaded = False
    st.error(f"Error loading model artifacts: {e}")

# Design Header
st.title("🍔 Zomato Delivery AI — Dual-Prediction System")
st.markdown("Predict ETA (Minutes) and Late Delivery Risk in real-time.")
st.divider()

if artifacts_loaded:
    # Input Form Layout
    col1, col2 = st.columns(2)

    with col1:
        distance_km = st.number_input("Delivery Distance (km)", min_value=1.0, max_value=25.0, value=6.0, step=0.5)
        driver_age = st.slider("Delivery Person Age", min_value=18, max_value=50, value=25)
        driver_rating = st.slider("Delivery Person Rating", min_value=1.0, max_value=5.0, value=4.5, step=0.1)

    with col2:
        traffic = st.selectbox("Road Traffic Density", ["Low", "Medium", "High", "Jam"])
        weather = st.selectbox("Weather Conditions", ["Sunny", "Cloudy", "Windy", "Stormy", "Sandstorms", "Fog"])
        festival = st.selectbox("Is there a Festival?", ["No", "Yes"])

    # Non-configurable inputs but required by the model
    vehicle_condition = st.selectbox("Vehicle Condition (0 = Poor, 1 = Average, 2 = Excellent)", [0, 1, 2], index=1)
    multiple_deliveries = st.selectbox("Number of other deliveries", [0, 1, 2, 3], index=1)

    if st.button("Calculate ETA & Delivery Risk", type="primary"):
        # Prepare raw input matching the dictionary format of sample_input
        raw_input = pd.DataFrame([{
            "distance_km": distance_km,
            "Delivery_person_Age": driver_age,
            "Delivery_person_Ratings": driver_rating,
            "Vehicle_condition": vehicle_condition,
            "multiple_deliveries": multiple_deliveries,
            "Road_traffic_density": traffic,
            "Weather_conditions": weather,
            "Festival": festival
        }])

        # Process One-Hot Encoding and align columns
        encoded_input = pd.get_dummies(raw_input).reindex(columns=feature_columns, fill_value=0)

        # Generate predictions
        eta_pred = eta_model.predict(encoded_input)[0]
        late_risk_prob = late_model.predict_proba(encoded_input)[0, 1]

        # Output Results UI
        st.subheader("🎯 Predictions")
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.metric("Estimated Time of Arrival (ETA)", f"{eta_pred:.1f} mins")

        with res_col2:
            st.metric("Late Delivery Probability (>30 min)", f"{late_risk_prob * 100:.1f}%")

        # Display visual warnings if late delivery is highly probable
        if late_risk_prob > 0.5:
            st.warning("⚠️ High risk of late delivery! Consider assigning a priority partner.")
        else:
            st.success("✅ Order is highly likely to arrive on time!")
