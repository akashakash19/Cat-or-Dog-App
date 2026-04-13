import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image

# ---------------- CONFIG ----------------
st.set_page_config(page_title="AI Classifier", layout="centered")

# ---------------- CUSTOM UI ----------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f172a, #1e293b);
}
.title {
    text-align: center;
    font-size: 45px;
    font-weight: bold;
    color: #38bdf8;
}
.subtitle {
    text-align: center;
    color: #94a3b8;
    margin-bottom: 25px;
}
.card {
    padding: 20px;
    border-radius: 15px;
    background-color: #1e293b;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.4);
}
.result {
    text-align: center;
    font-size: 28px;
    font-weight: bold;
    margin-top: 20px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">🐶🐱 AI Image Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload or Capture Image (Mobile Supported)</div>', unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("cat_dog_model.keras")

model = load_model()

# ---------------- INPUT ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)

uploaded_file = st.file_uploader("📂 Upload Image", type=["jpg","png"])
camera_image = st.camera_input("📸 Take Photo")

st.markdown('</div>', unsafe_allow_html=True)

image = None

if uploaded_file:
    image = Image.open(uploaded_file)

elif camera_image:
    image = Image.open(camera_image)

# ---------------- PREDICTION ----------------
if image is not None:
    st.image(image, caption="📷 Selected Image", use_column_width=True)

    img = np.array(image)
    img = cv2.resize(img, (224,224))
    img = img / 255.0
    img = np.reshape(img, [1,224,224,3])

    with st.spinner("🔍 Analyzing Image..."):
        prediction = model.predict(img)
        confidence = prediction[0][0]

    if confidence > 0.5:
        st.markdown(f'<div class="result">🐶 DOG ({confidence:.2f})</div>', unsafe_allow_html=True)
        st.progress(float(confidence))
    else:
        st.markdown(f'<div class="result">🐱 CAT ({1-confidence:.2f})</div>', unsafe_allow_html=True)
        st.progress(float(1-confidence))