# Image-Search

A visual product similarity search application built with **PyTorch (ResNet50)**, **FAISS**, and **Streamlit**. Upload any product image to retrieve the most visually similar items from the indexed catalog.

## How It Works

1. **Feature Extraction:** Each image is resized to `224x224`, normalized with ImageNet statistics, and passed through a pretrained **ResNet50** backbone (`ResNet50_Weights.DEFAULT`) with its final classification layer (`fc`) removed (`torch.nn.Identity()`) to produce L2-normalized feature embeddings.
2. **Vector Indexing & Search:** Precomputed embeddings for 7,219 images are stored in `faiss_index.bin` using `faiss.IndexFlatIP` (inner product on normalized vectors = cosine similarity), paired with file path metadata in `image_mapping.json`.
3. **Interactive Web UI:** The Streamlit app (`app.py`) lets you upload a query image (`.jpg`, `.jpeg`, `.png`, `.webp`), select the number of similar results (`1`–`10`), and inspect the top matches alongside their similarity scores.

## Project Structure

```text
.
├── app.py                     # Streamlit web application
├── requirements.txt           # Python dependencies (CPU PyTorch + FAISS + Streamlit)
├── faiss_index.bin            # Prebuilt FAISS IndexFlatIP index
├── image_mapping.json         # Ordered list mapping FAISS index IDs to image paths
├── image_search_local.ipynb   # Notebook to rebuild the index and test searches locally
└── images/                    # Indexed product image dataset (7,219 images)
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/mohamedyousef356ff-a11y/Image-Search.git
cd Image-Search
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit app

```bash
streamlit run app.py
```

Then open the local URL printed by Streamlit in your browser, upload a product image, and adjust the **Number of similar results** slider.

## Rebuilding the Index (Optional)

If you add, remove, or replace images inside `images/`, open and run `image_search_local.ipynb` in order. It scans the `images/` folder, extracts ResNet50 embeddings, and regenerates `faiss_index.bin` and `image_mapping.json`.
