import streamlit as st
import numpy as np
from PIL import Image
import joblib

pca = joblib.load("pca_model.pkl")

st.title("Eigenfaces Demo")

file = st.file_uploader("Upload face", type=["jpg", "png"])

if file:
    img = Image.open(file).convert("L").resize((64, 64))
    x = (np.array(img) / 255.0).reshape(1, -1)

    z = pca.transform(x)
    recon = pca.inverse_transform(z).reshape(64, 64)

    c1, c2 = st.columns(2)
    c1.image(x.reshape(64,64), caption="Original", width="stretch", clamp=True)
    c2.image(recon, caption="Reconstructed", width="stretch", clamp=True)

    st.write("Embedding (first 10 values):", z[0][:10])