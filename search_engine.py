import json
from pathlib import Path
import faiss
import numpy as np
import onnxruntime as ort
from PIL import Image

INDEX_PATH = Path("faiss_index.bin")
MAPPING_PATH = Path("image_mapping.json")
ONNX_MODEL_PATH = Path("resnet50_embed.onnx")
IMAGES_DIR = Path("images")

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resize and normalize a PIL image into a (1, 3, 224, 224) float32 tensor."""
    resized = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def load_search_resources(
    index_path: Path = INDEX_PATH,
    mapping_path: Path = MAPPING_PATH,
    model_path: Path = ONNX_MODEL_PATH,
):
    """Load ResNet50 ONNX session, preprocessing function, FAISS index, and image mapping."""
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    index = faiss.read_index(str(index_path))
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    for entry in mapping:
        if "path" in entry:
            entry["path"] = entry["path"].replace("\\", "/")

    return session, preprocess_image, index, mapping


def get_embedding(image: Image.Image, session, preprocess) -> np.ndarray:
    """Compute an L2-normalized ResNet50 embedding using ONNX Runtime."""
    tensor = preprocess(image)
    input_name = session.get_inputs()[0].name
    vec = session.run(None, {input_name: tensor})[0].astype("float32")
    norm = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / np.maximum(norm, 1e-12)


def search_similar(
    image: Image.Image,
    session,
    preprocess,
    index,
    mapping: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """Return top-k similar image entries with cosine similarity scores."""
    if not mapping:
        return []

    query_vec = get_embedding(image, session, preprocess)
    k = min(top_k, len(mapping))
    scores, indices = index.search(query_vec, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(mapping):
            continue
        rel_path = mapping[idx]["path"].replace("\\", "/")
        results.append({
            "rank": len(results) + 1,
            "path": rel_path,
            "similarity": round(max(0.0, float(score)), 4),
        })
    return results
