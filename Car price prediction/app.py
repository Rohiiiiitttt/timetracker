import streamlit as st
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import pickle

# Load the trained model and polynomial transformer
model = pickle.load(open("car_price_model.pkl", "rb"))
poly = pickle.load(open("poly_transform.pkl", "rb"))

st.title("🚗 Car Price Predictor (Polynomial Regression)")

# Input features from user
present_price = st.slider("Present Price (in lakhs)", 1.0, 30.0, 5.0)
kms_driven = st.slider("Kilometers Driven", 1000, 200000, 40000, step=500)
fuel_type = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
seller_type = st.selectbox("Seller Type", ["Dealer", "Individual"])
transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
owner = st.selectbox("Owner", [0, 1, 2, 3])
car_age = st.slider("Car Age (in years)", 0, 20, 5)

# Map inputs to encoded values (based on your training)
fuel_map = {"Petrol": 1, "Diesel": 0, "CNG": 2}
seller_map = {"Dealer": 0, "Individual": 1}
trans_map = {"Manual": 1, "Automatic": 0}

input_data = pd.DataFrame([{
    "Present_Price": present_price,
    "Kms_Driven": kms_driven,
    "Fuel_Type": fuel_map[fuel_type],
    "Seller_Type": seller_map[seller_type],
    "Transmission": trans_map[transmission],
    "Owner": owner,
    "Car_Age": car_age
}])

# Transform and predict
input_poly = poly.transform(input_data)
predicted_price = model.predict(input_poly)[0]

st.subheader(f"💰 Predicted Selling Price: ₹{predicted_price:.2f} lakhs")
