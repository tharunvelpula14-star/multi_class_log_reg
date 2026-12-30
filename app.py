import streamlit as st
import pandas as pd
import joblib


# ---------------------------------------
# Page Configuration
# ---------------------------------------

st.set_page_config(
    page_title="Crop Recommendation",
    page_icon="🌱",
    layout="centered"
)


# ---------------------------------------
# Load Saved Model
# ---------------------------------------

model_data = joblib.load(
    "crop_logistic_model.pkl"
)

model = model_data["model"]
scaler = model_data["scaler"]
features = model_data["features"]


# ---------------------------------------
# Title
# ---------------------------------------

st.title("🌱 Crop Recommendation System")

st.write(
    "Enter the soil and environmental conditions "
    "to predict the most suitable crop."
)


# ---------------------------------------
# Input Section
# ---------------------------------------

st.subheader("🌾 Soil Information")

col1, col2 = st.columns(2)

with col1:

    nitrogen = st.number_input(
        "Nitrogen (N)",
        min_value=0.0,
        max_value=200.0,
        value=80.0
    )

    phosphorus = st.number_input(
        "Phosphorus (P)",
        min_value=0.0,
        max_value=200.0,
        value=40.0
    )

    potassium = st.number_input(
        "Potassium (K)",
        min_value=0.0,
        max_value=200.0,
        value=40.0
    )

    soil_ph = st.number_input(
        "Soil pH",
        min_value=0.0,
        max_value=14.0,
        value=6.5
    )


with col2:

    temperature = st.number_input(
        "Temperature (°C)",
        min_value=0.0,
        max_value=50.0,
        value=25.0
    )

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )

    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        max_value=500.0,
        value=150.0
    )


# ---------------------------------------
# Prediction Button
# ---------------------------------------

st.divider()

if st.button(
    "🌱 Recommend Crop",
    use_container_width=True
):

    # Create input DataFrame
    input_data = pd.DataFrame(
        [[
            nitrogen,
            phosphorus,
            potassium,
            temperature,
            humidity,
            rainfall,
            soil_ph
        ]],
        columns=features
    )


    # Scale input
    input_scaled = scaler.transform(
        input_data
    )


    # Prediction
    prediction = model.predict(
        input_scaled
    )

    predicted_crop = prediction[0]


    # Probabilities
    probabilities = model.predict_proba(
        input_scaled
    )[0]


    # ---------------------------------------
    # Display Prediction
    # ---------------------------------------

    st.success(
        f"🌾 Recommended Crop: {predicted_crop}"
    )


    # ---------------------------------------
    # Display Probabilities
    # ---------------------------------------

    st.subheader(
        "📊 Crop Prediction Probabilities"
    )

    probability_df = pd.DataFrame({
        "Crop": model.classes_,
        "Probability": probabilities
    })

    probability_df["Probability"] = (
        probability_df["Probability"] * 100
    ).round(2)


    st.dataframe(
        probability_df,
        use_container_width=True,
        hide_index=True
    )


    # ---------------------------------------
    # Bar Chart
    # ---------------------------------------

    chart_df = probability_df.set_index(
        "Crop"
    )

    st.bar_chart(
        chart_df["Probability"]
    )


    # ---------------------------------------
    # Explanation
    # ---------------------------------------

    st.info(
        f"The model predicts **{predicted_crop}** "
        "because it has the highest predicted "
        "probability among the available crops."
    )