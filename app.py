import json
from pathlib import Path
import faiss
import numpy as np
from PIL import Image
import streamlit as st
import torch
from torchvision import models, transforms

st.set_page_config(page_title="Image Search", layout="wide")
st.title("Visual Product Image Search")

INDEX_PATH = Path("faiss_index.bin")
MAPPING_PATH = Path("image_mapping.json")

@st.cache_resource
def load_resources():
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    index = faiss.read_index(str(INDEX_PATH))
    with open(MAPPING_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    return model, preprocess, index, mapping

def get_embedding(image: Image.Image, model, preprocess) -> np.ndarray:
    tensor = preprocess(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        vec = model(tensor)
        vec = torch.nn.functional.normalize(vec, p=2, dim=1)
    return vec.numpy().astype("float32")

if not INDEX_PATH.exists() or not MAPPING_PATH.exists():
    st.error("Missing required index files: faiss_index.bin or image_mapping.json.")
    st.stop()

model, preprocess, index, mapping = load_resources()

uploaded_file = st.file_uploader("Upload a product image", type=["jpg", "jpeg", "png", "webp"])
top_k = st.slider("Number of similar results", min_value=1, max_value=10, value=5)

if uploaded_file is not None:
    query_img = Image.open(uploaded_file).convert("RGB")

    col_q, col_res = st.columns([1, 3])
    with col_q:
        st.subheader("Query Image")
        st.image(query_img, use_container_width=True)

    query_vec = get_embedding(query_img, model, preprocess)
    k = min(top_k, len(mapping))
    scores, indices = index.search(query_vec, k)

    with col_res:
        st.subheader(f"Top {k} Similar Products")
        cols = st.columns(min(k, 5))
        shown = 0
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(mapping):
                continue
            img_path = Path(mapping[idx]["path"].replace("\\", "/"))
            with cols[shown % len(cols)]:
                if img_path.exists():
                    st.image(str(img_path), use_container_width=True)
                    st.caption(f"#{shown + 1} | Similarity: {max(0.0, float(score)):.1%}")
                else:
                    st.warning(f"Image not found: {img_path}")
            shown += 1