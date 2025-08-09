import os
import numpy as np
import tensorflow as tf
import cv2
import streamlit as st
from tensorflow.keras.models import load_model

# Define constants
img_size = (224, 224)
model_path = 'hotspot_classifier.h5'

# Load the trained model
if not os.path.exists(model_path):
    st.error("Model file not found! Please train the model first.")
    st.stop()
else:
    model = load_model(model_path)
    st.success("✅ Model loaded successfully!")

# Function to predict image
def predict_image(img_array, threshold=0.51, temperature=2.5):
    img_array = np.expand_dims(img_array, axis=0)  # Expand dimensions for model input
    logits = model.predict(img_array)
    scaled_output = tf.nn.sigmoid(logits / temperature)
    confidence = float(scaled_output[0][0])

    if confidence <= threshold:
        return f"✅ Hotspot detected with {confidence:.2f} confidence"
    else:
        return f"❌ Not a Hotspot with {1 - confidence:.2f} confidence"

# Streamlit UI
st.title("🌍 Natural Disaster Hotspot Detection")
st.write("Upload an image to check if it's a natural disaster hotspot.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])
if uploaded_file is not None:
    # Read image file
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)  # Resize to match model input
    img = img / 255.0  # Normalize image
    
    # Display uploaded image
    st.image(img, caption="Uploaded Image", use_container_width=True)
    
    # Predict
    if st.button("Predict"): 
        result = predict_image(img)
        st.write(result)
