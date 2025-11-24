# Enhanced app.py with Webcam Support, Confidence Score, and YouTube Recommendations
import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import os
from main import train_and_save_emotion_model, predict_emotion_from_image, MODEL_PATH, EMOTION_LABELS, IMG_SIZE

st.set_page_config(page_title="Mood-Based Music Recommender", page_icon="🎵")

@st.cache_resource
def load_and_initialize_resources():
    model = None
    face_cascade = None

    if not os.path.exists(MODEL_PATH):
        st.info(f"Model not found at '{MODEL_PATH}'. Starting model training...")
        with st.spinner("Training the emotion recognition model..."):
            if not train_and_save_emotion_model():
                st.error("Model training failed.")
                return None, None

    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        if not model.compiled_metrics:
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        print("Emotion recognition model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if face_cascade.empty():
        print("Error loading Haar cascade.")
        face_cascade = None
    else:
        print("Face detection classifier loaded successfully!")

    return model, face_cascade

model, face_cascade = load_and_initialize_resources()

st.title("📸 Mood-Based Music Recommender 🎶")
st.markdown("Upload or capture a selfie and I’ll detect your mood and recommend music!")

if model is None or face_cascade is None:
    st.warning("App not ready. Fix loading issues above.")
else:
    uploaded_file = st.file_uploader("Upload a selfie...", type=["jpg", "jpeg", "png"])
    captured_img = st.camera_input("...or take a selfie")

    image_source = uploaded_file or captured_img

    if image_source is not None:
        col1, col2 = st.columns(2)
        col1.image(image_source, caption='Input Selfie', use_container_width=True)

        emotion_result, processed_img = predict_emotion_from_image(image_source, model, face_cascade)

        if isinstance(emotion_result, str) and "(" not in emotion_result:
            st.warning(emotion_result)
            if processed_img is not None:
                col2.image(processed_img, caption='Analyzed Image (No face detected)', use_container_width=True)
            else:
                col2.image(image_source, caption='Original Image (not decoded)', use_container_width=True)
        else:
            col2.image(processed_img, caption='Face Detected & Processed.', use_container_width=True)
            st.success(f"Detected Mood: **{emotion_result}**")
            st.markdown("---")
            st.subheader("🎵 Music Recommendation")
            search_query = emotion_result.split('(')[0].strip() + " mood music"
            st.markdown(f"[Click to listen on YouTube](https://www.youtube.com/results?search_query={search_query.replace(' ', '+')})", unsafe_allow_html=True)
    else:
        st.info("Upload or capture a selfie to get started.")

st.markdown("---")
st.caption("Developed using TensorFlow, OpenCV, and Streamlit.")
