import json
from pathlib import Path
from PIL import Image
import streamlit as st

from search_engine import (
    INDEX_PATH,
    MAPPING_PATH,
    ONNX_MODEL_PATH,
    load_search_resources,
    search_similar,
)

st.set_page_config(page_title="Image Search", layout="wide")
st.title("Visual Product Image Search")


@st.cache_resource
def get_resources():
    return load_search_resources()


if not INDEX_PATH.exists() or not MAPPING_PATH.exists() or not ONNX_MODEL_PATH.exists():
    st.error("Missing required model/index files: faiss_index.bin, image_mapping.json, or resnet50_embed.onnx.")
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

metrics_path = Path("metrics.json")
if metrics_path.exists():
    with open(metrics_path, "r", encoding="utf-8") as f:
        bench = json.load(f)
    eff = bench.get("efficiency", {})
    ret = bench.get("retrieval_accuracy", {})
    with st.expander("Model Accuracy & Benchmark Metrics", expanded=False):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Exact Top-1", f"{ret.get('exact_image', {}).get('top1_accuracy_pct', 0)}%")
        m2.metric("Flip Top-1", f"{ret.get('horizontal_flip', {}).get('top1_accuracy_pct', 0)}%")
        m3.metric("Crop 85% Top-5", f"{ret.get('center_crop_85pct', {}).get('top5_recall_pct', 0)}%")
        m4.metric("Avg Query Latency", f"{eff.get('avg_query_latency_ms', 0)} ms")
        st.caption(bench.get("evaluation_note", ""))
        if ret:
            rows = [{"scenario": k, **v} for k, v in ret.items()]
            st.dataframe(rows, use_container_width=True)
