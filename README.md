---
title: Image Search API
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.33.0
app_file: hf_app.py
pinned: false
---

# Image-Search

A visual product similarity search application and REST API built with **ResNet50 (ONNX Runtime)**, **FAISS**, **FastAPI**, and **Streamlit**. Upload any product image to retrieve the most visually similar items from the indexed catalog.

## How It Works

1. **Feature Extraction:** Each image is resized to `224x224`, normalized with ImageNet statistics, and passed through the exported **ResNet50** backbone (`resnet50_embed.onnx`, `fc=Identity`) via **ONNX Runtime** to produce L2-normalized 2048-D embeddings without requiring PyTorch at runtime.
2. **Vector Indexing & Search:** Precomputed embeddings for 7,219 images are stored in `faiss_index.bin` using `faiss.IndexFlatIP` (inner product on normalized vectors = cosine similarity), paired with file path metadata in `image_mapping.json`.
3. **Two Interfaces:**
   - **REST API (`api.py`):** FastAPI service with `/health`, `/search`, `/metrics`, interactive Swagger docs (`/docs`), static image serving (`/images/...`), and CORS enabled.
   - **Web UI (`app.py`):** Streamlit app for interactive visual testing.

## Project Structure

```text
.
├── api.py                     # FastAPI REST API server
├── app.py                     # Streamlit web application
├── search_engine.py           # Shared ONNX Runtime + FAISS search logic
├── resnet50_embed.onnx        # Exported ResNet50 feature extractor (89.6 MB)
├── evaluate.py                # Retrieval accuracy & latency benchmark script
├── metrics.json               # Saved benchmark evaluation report
├── render.yaml                # Render Free Tier blueprint config
├── requirements.txt           # Lightweight runtime dependencies (no PyTorch required)
├── Dockerfile                 # Container config for cloud hosting
├── faiss_index.bin            # Prebuilt FAISS IndexFlatIP index
├── image_mapping.json         # Ordered list mapping FAISS index IDs to image paths
├── image_search_local.ipynb   # Notebook to rebuild the index locally
└── images/                    # Indexed product image dataset (7,219 images)
```

## Getting Started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the FastAPI server

```bash
uvicorn api:app --host 0.0.0.0 --port 8001
```

- Interactive API docs: `http://localhost:8001/docs`
- Health check: `GET /health`
- Search endpoint: `POST /search?top_k=5` with form-data `file=@product.jpg`

Example with `curl`:

```bash
curl -X POST "http://localhost:8001/search?top_k=5" -F "file=@images/10000.jpg"
```

### 3. Run the Streamlit UI (Optional)

```bash
streamlit run app.py
```

## Free Deployment on Render (512 MB RAM Compatible)

Because inference runs via **ONNX Runtime** instead of PyTorch (~243 MB RAM loaded vs ~555 MB with PyTorch), this API fits comfortably on **Render Free Tier**:

1. Open https://dashboard.render.com and sign in with GitHub.
2. Click **New +** -> **Web Service** -> select **`Image-Search`** (or **New +** -> **Blueprint** to use `render.yaml`).
3. Set:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
   - **Instance Type:** `Free`

## Model Accuracy & Benchmark Results

Evaluated via `python evaluate.py --sample-size 100 --top-k 5` (500 total queries across exact and perturbed user-photo scenarios on CPU; catalog size = 7,219 images):

| Query Scenario | Top-1 Accuracy | Top-5 Recall | MRR@5 | Mean Top-1 Similarity |
| --- | --- | --- | --- | --- |
| `exact_image` | **99.0%** | **100.0%** | 0.9950 | 1.0000 |
| `horizontal_flip` | **99.0%** | **100.0%** | 0.9950 | 0.9726 |
| `center_crop_85pct` | **92.0%** | **98.0%** | 0.9483 | 0.9329 |
| `brightness_jpeg_noise` | **79.0%** | **92.0%** | 0.8403 | 0.9152 |
| `combined_perturbation` | **68.0%** | **89.0%** | 0.7632 | 0.8797 |

- **Resource Load Time:** `0.867 s`
- **Average Query Latency:** `75.56 ms` (`13.23 queries/sec` on CPU)

*(Because the catalog has no external class labels, accuracy is measured as Top-1/Top-5 retrieval accuracy and MRR under exact and realistic image perturbations.)*

## Rebuilding the Index (Optional)

If you add, remove, or replace images inside `images/`, run `image_search_local.ipynb` in order to regenerate `faiss_index.bin` and `image_mapping.json`.
