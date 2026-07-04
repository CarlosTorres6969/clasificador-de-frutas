import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import json
import cv2

# Configuración de página
st.set_page_config(
    page_title="Clasificador de Frutas",
    page_icon="🍎",
    layout="centered"
)

# Título
st.title("🍎 Clasificador de Frutas")
st.markdown("Sube una imagen de una fruta y el modelo predecirá su categoría.")


@st.cache_resource
def load_model():
    return keras.models.load_model('best_fruit_model.keras')


@st.cache_resource
def load_class_names():
    with open('class_names.json', 'r') as f:
        class_names = json.load(f)
    return {int(k): v for k, v in class_names.items()}


def preprocess_image(img, img_size=100):
    img = img.resize((img_size, img_size))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict(image, model, class_names):
    processed = preprocess_image(image)
    predictions = model.predict(processed, verbose=0)[0]
    top_idx = int(np.argmax(predictions))
    confidence = float(predictions[top_idx])
    return class_names[top_idx], confidence, predictions


# Cargar modelo y clases
with st.spinner("Cargando modelo..."):
    model = load_model()
    class_names = load_class_names()

st.success("Modelo cargado correctamente")

# Subida de imagen
uploaded_file = st.file_uploader(
    "Elige una imagen de fruta",
    type=['jpg', 'jpeg', 'png']
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Imagen cargada", use_container_width=True)

    with col2:
        with st.spinner("Clasificando..."):
            label, confidence, all_preds = predict(image, model, class_names)

        st.markdown(f"### 🏷️ Predicción: **{label}**")
        st.markdown(f"### 🎯 Confianza: **{confidence:.2%}**")

        # Barra de progreso
        st.progress(confidence)

        # Top 5 predicciones
        st.markdown("### Top 5 predicciones")
        top5 = np.argsort(all_preds)[::-1][:5]
        for rank, idx in enumerate(top5, 1):
            prob = all_preds[idx]
            st.markdown(f"{rank}. **{class_names[int(idx)]}**: {prob:.2%}")
            st.progress(float(prob))

    st.markdown("---")
    st.caption("Modelo entrenado con el dataset Fruits-360 de Kaggle")
else:
    st.info("Sube una imagen para comenzar la clasificación.")

# Footer con información del alumno
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #888; font-size: 0.9em;'>
        <b>José Carlos Torres Donaire</b> - 20211920141<br>
        Clase: Inteligencia Artificial
    </div>
    """,
    unsafe_allow_html=True
)
