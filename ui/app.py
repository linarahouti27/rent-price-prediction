import requests
import streamlit as st

API_URL = "http://localhost:8000/predict"  # adjust if your FastAPI runs elsewhere

col1, col2, col3 = st.columns([1, 1, 1])
with col2:
    st.image("ui/assets/logo.png", width=200)

st.title("Rent Price Predictor")

city = st.selectbox("City", ["Rabat", "Casablanca", "Marrakech", "Tanger", "Agadir"])
district = st.text_input("District", "Agdal")
house_type = st.selectbox("House type", ["appartement", "studio", "villa"])
bedrooms = st.number_input("Bedrooms", min_value=0, value=2, step=1)
bathrooms = st.number_input("Bathrooms", min_value=0, value=1, step=1)
house_size = st.number_input("House size (m²)", min_value=1.0, value=85.0, step=1.0)

if st.button("Predict rent price"):
    payload = {
        "city": city,
        "district": district,
        "house_type": house_type,
        "number_of_bedrooms": bedrooms,
        "number_of_bathrooms": bathrooms,
        "house_size": house_size,
    }
    try:
        response = requests.post(API_URL, json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        st.success(f"Predicted rent: {result['predicted_price_mad']:.0f} MAD")
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach the API: {e}")
