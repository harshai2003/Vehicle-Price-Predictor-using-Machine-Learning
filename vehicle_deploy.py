import streamlit as st
import pickle
import pandas as pd
import base64

# Set background image from local JPG file
def set_background(image_file):
    with open(image_file, "rb") as image:
        encoded = base64.b64encode(image.read()).decode()
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/jpg;base64,{encoded}");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
            background-position: center;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# ✅ Set your image file name here
set_background("car_pics.jpg")  # Replace with your image file name

# Load trained model
with open('rf_model.pkl', 'rb') as f:
    model = pickle.load(f)

# App title
st.title("🚗 Vehicle Price Prediction")
st.markdown("Enter vehicle details to predict its estimated price.")

# Input fields
name = st.text_input("Full Name (e.g. Toyota Corolla 2020)")
make = st.text_input("Make (e.g. Toyota)")
model_name = st.text_input("Model (e.g. Corolla)")
year = st.number_input("Year", min_value=1990, max_value=2025, value=2020)
engine = st.text_input("Engine (e.g. 1197)")
cylinders = st.number_input("Cylinders", min_value=1, max_value=12, value=4)
fuel = st.selectbox("Fuel Type", ["Gasoline", "Diesel", "Electric", "Hybrid"])
mileage = st.number_input("Mileage (in km)", min_value=0, max_value=500000)
transmission = st.selectbox("Transmission", ['Automatic', 'Manual', 'CVT'])
trim = st.text_input("Trim (e.g. XLE Sport)")
body = st.selectbox("Body Type", ["Sedan", "SUV", "Truck", "Coupe", "Van"])
doors = st.selectbox("Doors", [2, 4, 5])
exterior_color = st.text_input("Exterior Color")
interior_color = st.text_input("Interior Color")
drivetrain = st.selectbox("Drivetrain", ["FWD", "RWD", "AWD", "4WD"])

# Predict button
if st.button("Predict Price"):
    # Create input DataFrame
    input_data = {
        'name': name,
        'make': make,
        'model': model_name,
        'year': year,
        'engine': engine,
        'cylinders': cylinders,
        'fuel': fuel,
        'mileage': mileage,
        'transmission': transmission,
        'trim': trim,
        'body': body,
        'doors': doors,
        'exterior_color': exterior_color,
        'interior_color': interior_color,
        'drivetrain': drivetrain
    }

    input_df = pd.DataFrame([input_data])

    # Encode categorical variables
    for col in input_df.columns:
        if input_df[col].dtype == 'object':
            input_df[col] = input_df[col].astype('category').cat.codes

    # Check if model expects same features
    expected_features = model.feature_names_in_
    missing = set(expected_features) - set(input_df.columns)
    if missing:
        st.error(f"Missing input features: {missing}")
    else:
        prediction = model.predict(input_df)[0]
        st.success(f" Vehicle Price is: ₹{prediction:,.2f}")
