import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

st.set_page_config(
    page_title="DeepFake Detection App",
    layout="centered"
)

@st.cache_resource
def load_custom_model():
    try:
        model = tf.keras.models.load_model('DeepFake.h5')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop() 

def preprocess_image(image):
    image = image.resize((128, 128))
    image_array = np.array(image)
    image_array = image_array.astype('float32') / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array


model = load_custom_model()

st.title("DeepFake Image Detection")
uploaded_file = st.file_uploader("Choose an Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption='Uploaded Image', use_column_width=True)

    if st.button('Analyze Image'):
        with st.spinner('Analyzing...'):
            processed_image = preprocess_image(image)

            prediction = model.predict(processed_image)
            score = prediction[0][0]

            with col2:
                st.subheader("Analysis Result")

                if score > 0.5:
                    st.error("Result: **DeepFake** image.")
                else:
                    st.success("Result: **Real** image.")

else:
    st.warning("Please upload an image file to get started.")