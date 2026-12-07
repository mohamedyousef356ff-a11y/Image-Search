import json
from pathlib import Path
import faiss
import numpy as np
from PIL import Image
import torch
from torchvision import models, transforms

INDEX_PATH = Path("faiss_index.bin")
MAPPING_PATH = Path("image_mapping.json")
IMAGES_DIR = Path("images")


def load_search_resources(
    index_path: Path = INDEX_PATH,
    mapping_path: Path = MAPPING_PATH,
):
    """Load ResNet50 feature extractor, preprocessing pipeline, FAISS index, and image mapping."""
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    index = faiss.read_index(str(index_path))
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    for entry in mapping:
        if "path" in entry:
            entry["path"] = entry["path"].replace("\\", "/")

    return model, preprocess, index, mapping


def get_embedding(image: Image.Image, model, preprocess) -> np.ndarray:
    """Compute an L2-normalized ResNet50 embedding for a PIL image."""
    tensor = preprocess(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        vec = model(tensor)
        vec = torch.nn.functional.normalize(vec, p=2, dim=1)
    return vec.numpy().astype("float32")


def search_similar(
    image: Image.Image,
    model,
    preprocess,
    index,
    mapping: list[dict],
    top_k: int = 5,
) -> list[dict]:
    """Return top-k similar image entries with cosine similarity scores."""
    if not mapping:
        return []

    query_vec = get_embedding(image, model, preprocess)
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
