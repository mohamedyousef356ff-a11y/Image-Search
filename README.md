# Image-Search

A visual product similarity search application and REST API built with **PyTorch (ResNet50)**, **FAISS**, **FastAPI**, and **Streamlit**. Upload any product image to retrieve the most visually similar items from the indexed catalog.

## How It Works

1. **Feature Extraction:** Each image is resized to `224x224`, normalized with ImageNet statistics, and passed through a pretrained **ResNet50** backbone (`ResNet50_Weights.DEFAULT`) with its final classification layer (`fc`) removed (`torch.nn.Identity()`) to produce L2-normalized feature embeddings.
2. **Vector Indexing & Search:** Precomputed embeddings for 7,219 images are stored in `faiss_index.bin` using `faiss.IndexFlatIP` (inner product on normalized vectors = cosine similarity), paired with file path metadata in `image_mapping.json`.
3. **Two Interfaces:**
   - **REST API (`api.py`):** FastAPI service with `/health`, `/search`, `/metrics`, interactive Swagger docs (`/docs`), static image serving (`/images/...`), and CORS enabled.
   - **Web UI (`app.py`):** Streamlit app for interactive visual testing.

## Project Structure

```text
.
├── api.py                     # FastAPI REST API server
├── app.py                     # Streamlit web application
├── search_engine.py           # Shared ResNet50 + FAISS search logic
├── evaluate.py                # Retrieval accuracy & latency benchmark script
├── metrics.json               # Saved benchmark evaluation report
├── requirements.txt           # Python dependencies
├── Dockerfile                 # Container config for free cloud hosting (e.g. HF Spaces)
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

## Free Deployment (Recommended: Hugging Face Spaces)

Because `PyTorch + ResNet50 + FAISS` requires ~1 GB of RAM, **Hugging Face Spaces (Free CPU Basic: 16 GB RAM, 2 vCPU)** is recommended over 512 MB free tiers:

1. Create a new Space on https://huggingface.co/spaces and choose **Docker** as the SDK.
2. Push this repository (or upload its files including `Dockerfile`, `api.py`, `search_engine.py`, `requirements.txt`, `faiss_index.bin`, `image_mapping.json`, and `images/`) to the Space.
3. Your live API will be available at `https://<your-username>-<space-name>.hf.space/docs`.

## Rebuilding the Index (Optional)

If you add, remove, or replace images inside `images/`, run `image_search_local.ipynb` in order to regenerate `faiss_index.bin` and `image_mapping.json`.

## Model Accuracy & Benchmark Results

Evaluated via `python evaluate.py --sample-size 100 --top-k 5` (500 total queries across exact and perturbed user-photo scenarios on CPU; catalog size = 7,219 images):

| Query Scenario | Top-1 Accuracy | Top-5 Recall | MRR@5 | Mean Top-1 Similarity |
| --- | --- | --- | --- | --- |
| `exact_image` | **99.0%** | **100.0%** | 0.9950 | 1.0000 |
| `horizontal_flip` | **99.0%** | **100.0%** | 0.9950 | 0.9726 |
| `center_crop_85pct` | **92.0%** | **98.0%** | 0.9483 | 0.9329 |
| `brightness_jpeg_noise` | **79.0%** | **92.0%** | 0.8403 | 0.9152 |
| `combined_perturbation` | **68.0%** | **89.0%** | 0.7632 | 0.8797 |

- **Resource Load Time:** `0.716 s`
- **Average Query Latency:** `212.37 ms` (`4.71 queries/sec` on CPU)

*(Because the catalog has no external class labels, accuracy is measured as Top-1/Top-5 retrieval accuracy and MRR under exact and realistic image perturbations.)*
