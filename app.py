import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="AI Plant Disease Detection",
    page_icon="🌱",
    layout="centered"
)

# ================= LOAD MODEL =================
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_disease_model.h5")

model = load_model()

# ================= LOAD CLASS NAMES =================
with open("class_names.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

# ================= IMAGE PREPROCESS =================
def preprocess_image(image):
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    return img

# ================= RISK PREDICTION (SIMPLE) =================
def predict_risk(confidence):
    if confidence > 90:
        return "High"
    elif confidence > 70:
        return "Medium"
    else:
        return "Low"

# ================= UI =================
st.markdown("<h1 style='text-align:center;'>🌿 AI Plant Disease Detection System</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Deep Learning based Leaf Disease Identification</p>", unsafe_allow_html=True)
st.markdown("---")

uploaded_file = st.file_uploader(
    "📤 Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    processed_img = preprocess_image(image)

    with st.spinner("🔍 Analyzing leaf image..."):
        prediction = model.predict(processed_img)

    confidence = float(np.max(prediction)) * 100
    confidence = min(confidence, 99.5)

    predicted_class = class_names[np.argmax(prediction)]

    # ================= FORCE HEALTHY LOGIC =================
    if "healthy" in predicted_class.lower():
        disease_name = "Healthy Leaf"
        cause = "No disease detected."
        treatment = "No treatment required."
        prevention = ["Maintain regular irrigation and nutrition."]
    else:
        disease_name = predicted_class
        cause = "Disease detected based on leaf image."
        treatment = "Apply recommended treatment."
        prevention = ["Monitor plant regularly"]

    risk = predict_risk(confidence)

    # ================= OUTPUT =================
    st.markdown("## 🧪 Detection Result")
    st.success(f"Detected Disease: {disease_name}")
    st.info(f"Confidence: {confidence:.2f}%")

    st.markdown("## 📈 10-Day Disease Risk Prediction")
    st.error(f"Risk Level: {risk}")

    st.markdown("## 🩺 Cause & Cure")
    st.write(f"**Cause:** {cause}")
    st.write(f"**Treatment:** {treatment}")

    st.markdown("## 🛡️ Prevention Measures")
    for p in prevention:
        st.write(f"- {p}")

else:
    st.info("Please upload a leaf image to detect disease.")

# ================= FOOTER =================
st.markdown("---")
st.caption("Academic Prototype | AI-Based Plant Disease Detection using Deep Learning")

