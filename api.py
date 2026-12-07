import io
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from search_engine import (
    IMAGES_DIR,
    INDEX_PATH,
    MAPPING_PATH,
    ONNX_MODEL_PATH,
    load_search_resources,
    search_similar,
)

state: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not INDEX_PATH.exists() or not MAPPING_PATH.exists() or not ONNX_MODEL_PATH.exists():
        raise RuntimeError(
            "Missing required files: faiss_index.bin, image_mapping.json, or resnet50_embed.onnx."
        )
    model, preprocess, index, mapping = load_search_resources()
    state["model"] = model
    state["preprocess"] = preprocess
    state["index"] = index
    state["mapping"] = mapping
    yield
    state.clear()


app = FastAPI(
    title="Image Search API",
    description="Visual product similarity search powered by ResNet50 and FAISS.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if IMAGES_DIR.exists():
    app.mount("/images", StaticFiles(directory=str(IMAGES_DIR)), name="images")


@app.get("/")
def root():
    return {
        "service": "Image Search API",
        "docs": "/docs",
        "health": "/health",
        "search_endpoint": "POST /search",
        "metrics_endpoint": "GET /metrics",
    }


@app.get("/metrics")
def metrics():
    metrics_path = Path("metrics.json")
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark metrics.json not found. Run evaluate.py first.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/health")
def health():
    mapping = state.get("mapping", [])
    return {
        "status": "ok",
        "indexed_images": len(mapping),
    }


@app.post("/search")
async def search(
    request: Request,
    file: UploadFile = File(..., description="Query product image (jpg, jpeg, png, webp)"),
    top_k: int = Query(5, ge=1, le=20, description="Number of similar products to return"),
):
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        query_img = Image.open(io.BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")

    matches = search_similar(
        query_img,
        state["model"],
        state["preprocess"],
        state["index"],
        state["mapping"],
        top_k=top_k,
    )

    base_url = str(request.base_url).rstrip("/")
    for item in matches:
        item["image_url"] = f"{base_url}/{item['path'].lstrip('/')}"

    return {
        "count": len(matches),
        "results": matches,
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("api:app", host="0.0.0.0", port=port)
