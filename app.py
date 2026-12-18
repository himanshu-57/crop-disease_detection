import json
import numpy as np
import streamlit as st
import keras
from PIL import Image
from huggingface_hub import hf_hub_download

REPO = "himanshu-57/plant-disease-model"

@st.cache_resource
def load():
    model = keras.models.load_model(hf_hub_download(REPO, "crop.keras"))
    classes = json.load(open(hf_hub_download(REPO, "classes.json")))
    return model, classes

model, classes = load()

def pretty(name):
    return name.replace("___", " - ").replace("_", " ")

st.title("Crop Disease Detection")
st.write("Upload a clear photo of a single leaf.")
file = st.file_uploader("Leaf image", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img)
    x = np.array(img.resize((224, 224)), dtype="float32")[None]
    probs = model.predict(x, verbose=0)[0]
    top = np.argsort(probs)[::-1][:3]

    best = probs[top[0]]
    if best < 0.6:
        st.warning(f"Low confidence ({best:.1%}). Try a clearer, closer photo of one leaf.")
    else:
        st.success(f"{pretty(classes[top[0]])} ({best:.1%})")

    st.write("Top 3 predictions:")
    for i in top:
        st.write(f"{pretty(classes[i])}: {probs[i]:.1%}")

    st.caption("Trained on PlantVillage lab photos, so field photos may be less accurate.")