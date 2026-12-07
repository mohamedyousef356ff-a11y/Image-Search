import argparse
import io
import json
import time
from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps

from search_engine import IMAGES_DIR, load_search_resources, search_similar


def apply_crop_resize(img: Image.Image, scale: float = 0.85) -> Image.Image:
    w, h = img.size
    cw, ch = int(w * scale), int(h * scale)
    left = (w - cw) // 2
    top = (h - ch) // 2
    return img.crop((left, top, left + cw, top + ch)).resize((w, h), Image.Resampling.BILINEAR)


def apply_jpeg_and_brightness(img: Image.Image, factor: float = 1.15, quality: int = 75) -> Image.Image:
    bright = ImageEnhance.Brightness(img).enhance(factor)
    buf = io.BytesIO()
    bright.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_combined(img: Image.Image) -> Image.Image:
    flipped = ImageOps.mirror(img)
    cropped = apply_crop_resize(flipped, scale=0.88)
    return apply_jpeg_and_brightness(cropped, factor=1.12, quality=75)


def evaluate_retrieval(sample_size: int = 100, top_k: int = 5) -> dict:
    t_load_start = time.perf_counter()
    model, preprocess, index, mapping = load_search_resources()
    load_time_s = round(time.perf_counter() - t_load_start, 3)

    valid_entries = [
        entry["path"].replace("\\", "/")
        for entry in mapping
        if Path(entry["path"].replace("\\", "/")).exists()
    ]
    step = max(1, len(valid_entries) // sample_size)
    sample_paths = valid_entries[::step][:sample_size]

    scenarios = {
        "exact_image": lambda im: im,
        "horizontal_flip": ImageOps.mirror,
        "center_crop_85pct": lambda im: apply_crop_resize(im, 0.85),
        "brightness_jpeg_noise": lambda im: apply_jpeg_and_brightness(im, 1.15, 75),
        "combined_perturbation": apply_combined,
    }

    scenario_metrics = {}
    total_queries = 0
    total_query_time = 0.0

    for name, transform_fn in scenarios.items():
        top1_hits = 0
        topk_hits = 0
        rr_sum = 0.0
        sim_sum = 0.0

        for rel_path in sample_paths:
            with Image.open(rel_path) as raw_im:
                query_im = transform_fn(raw_im.convert("RGB"))

            t0 = time.perf_counter()
            matches = search_similar(query_im, model, preprocess, index, mapping, top_k=top_k)
            elapsed = time.perf_counter() - t0
            total_query_time += elapsed
            total_queries += 1

            ranked_paths = [m["path"] for m in matches]
            if ranked_paths and ranked_paths[0] == rel_path:
                top1_hits += 1
            if rel_path in ranked_paths:
                rank_pos = ranked_paths.index(rel_path) + 1
                topk_hits += 1
                rr_sum += 1.0 / rank_pos
            if matches:
                sim_sum += matches[0]["similarity"]

        n = len(sample_paths)
        scenario_metrics[name] = {
            "top1_accuracy_pct": round(100.0 * top1_hits / n, 2),
            f"top{top_k}_recall_pct": round(100.0 * topk_hits / n, 2),
            f"mrr_at_{top_k}": round(rr_sum / n, 4),
            "mean_top1_similarity": round(sim_sum / n, 4),
        }

    avg_latency_ms = round((total_query_time / max(1, total_queries)) * 1000.0, 2)
    index_size_mb = round(Path("faiss_index.bin").stat().st_size / (1024 * 1024), 2)
    images_count = len(valid_entries)

    return {
        "model": "ResNet50 ONNX (ImageNet pretrained, fc=Identity, L2-normalized 2048-D)",
        "index_type": "FAISS IndexFlatIP (cosine similarity)",
        "catalog_size": images_count,
        "index_size_mb": index_size_mb,
        "sample_size": len(sample_paths),
        "evaluation_note": (
            "Dataset has no external class labels; accuracy is measured as Top-1/Top-5 "
            "retrieval accuracy and MRR across exact and perturbed user-photo queries."
        ),
        "efficiency": {
            "resource_load_time_s": load_time_s,
            "avg_query_latency_ms": avg_latency_ms,
            "queries_per_sec": round(1000.0 / avg_latency_ms, 2) if avg_latency_ms > 0 else 0.0,
        },
        "retrieval_accuracy": scenario_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Image-Search retrieval accuracy and latency.")
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", type=str, default="metrics.json")
    args = parser.parse_args()

    report = evaluate_retrieval(sample_size=args.sample_size, top_k=args.top_k)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
