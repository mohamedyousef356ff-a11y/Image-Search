from pathlib import Path
from PIL import Image
import streamlit as st

from search_engine import (
    INDEX_PATH,
    MAPPING_PATH,
    load_search_resources,
    search_similar,
)

st.set_page_config(page_title="Image Search", layout="wide")
st.title("Visual Product Image Search")


@st.cache_resource
def get_resources():
    return load_search_resources()


if not INDEX_PATH.exists() or not MAPPING_PATH.exists():
    st.error("Missing required index files: faiss_index.bin or image_mapping.json.")
    st.stop()

model, preprocess, index, mapping = get_resources()

uploaded_file = st.file_uploader("Upload a product image", type=["jpg", "jpeg", "png", "webp"])
top_k = st.slider("Number of similar results", min_value=1, max_value=10, value=5)

if uploaded_file is not None:
    query_img = Image.open(uploaded_file).convert("RGB")

    col_q, col_res = st.columns([1, 3])
    with col_q:
        st.subheader("Query Image")
        st.image(query_img, use_container_width=True)

    matches = search_similar(query_img, model, preprocess, index, mapping, top_k=top_k)

    with col_res:
        st.subheader(f"Top {len(matches)} Similar Products")
        cols = st.columns(max(1, min(len(matches), 5)))
        for shown, item in enumerate(matches):
            img_path = Path(item["path"])
            with cols[shown % len(cols)]:
                if img_path.exists():
                    st.image(str(img_path), use_container_width=True)
                    st.caption(f"#{item['rank']} | Similarity: {item['similarity']:.1%}")
                else:
                    st.warning(f"Image not found: {img_path}")
