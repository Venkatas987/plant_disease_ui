# Feature branch update for DevOps demonstration
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import random

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Plant Disease Detection",
    layout="centered"
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_disease_model.h5")

model = load_model()

# ---------------- LOAD CLASS NAMES ----------------
with open("class_names.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

# ---------------- IMAGE PREPROCESS ----------------
def preprocess_image(image):
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# ---------------- WEATHER ANALYSIS (SIMULATED) ----------------
def analyze_weather():
    weather = random.choice(["Dry", "Humid", "Normal"])
    temperature = random.randint(22, 38)
    humidity = random.randint(30, 85)
    return weather, temperature, humidity

# ---------------- DISEASE KNOWLEDGE BASE ----------------
def disease_info(disease):
    db = {
        "Apple___Apple_scab": {
            "cause": "Fungal infection promoted by cool and wet conditions.",
            "treatment": "Apply captan or sulfur fungicide.",
            "prevention": [
                "Prune infected leaves",
                "Avoid overhead irrigation",
                "Ensure proper airflow"
            ]
        },
        "Powdery_mildew": {
            "cause": "Fungal spores spreading in dry climates.",
            "treatment": "Spray sulfur-based fungicide.",
            "prevention": [
                "Increase air circulation",
                "Provide adequate sunlight",
                "Avoid excess nitrogen fertilizer"
            ]
        }
    }

    for key in db:
        if key.lower() in disease.lower():
            return db[key]

    return {
        "cause": "Environmental stress or unknown infection.",
        "treatment": "Use recommended fungicide.",
        "prevention": ["Monitor plant health regularly"]
    }

# ---------------- RISK PREDICTION ----------------
def predict_risk(confidence, weather):
    if confidence > 85 and weather == "Dry":
        return "High"
    elif confidence > 60:
        return "Medium"
    else:
        return "Low"

# ---------------- UI ----------------
st.title("🧪 Detection Result")

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image", use_column_width=True)

    processed_img = preprocess_image(image)

    prediction = model.predict(processed_img)
    confidence_raw = np.max(prediction) * 100

    # Limit overconfidence (UI calibration)
    confidence = min(confidence_raw, 99.5)

    predicted_class = class_names[np.argmax(prediction)]

    # Weather simulation
    weather, temp, humidity = analyze_weather()

    # Risk prediction
    risk = predict_risk(confidence, weather)

    # Disease info
    info = disease_info(predicted_class)

    # ---------------- OUTPUT ----------------
    st.success(f"Detected Disease: {predicted_class}")
    st.info(f"Confidence: {confidence:.2f}%")

    st.header("🌦 Weather Analysis")
    st.write(f"**Weather Condition:** {weather}")
    st.write(f"**Temperature:** {temp}°C")
    st.write(f"**Humidity:** {humidity}%")

    st.header("📈 10-Day Disease Risk Prediction")
    if risk == "High":
        st.error(f"Risk Level: {risk}")
    elif risk == "Medium":
        st.warning(f"Risk Level: {risk}")
    else:
        st.success(f"Risk Level: {risk}")

    st.header("🩺 Cause & Cure")
    st.write(f"**Cause:** {info['cause']}")
    st.write(f"**Treatment:** {info['treatment']}")

    st.header("🛡 Prevention Measures")
    for p in info["prevention"]:
        st.write(f"- {p}")

else:
    st.info("Please upload a leaf image to detect disease.")

st.markdown("---")
st.caption("Plant Disease Detection System using Deep Learning, Weather Analysis & Git Tools")


git status
git checkout -b feature-ui-change
git add .
git commit -m "updated UI text in plant disease app"


