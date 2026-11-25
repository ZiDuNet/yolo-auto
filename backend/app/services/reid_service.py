"""ReID embedding extraction and gallery search."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _normalise(features: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return features / norms


def extract_embeddings(
    model_path: str,
    images: list[Image.Image],
    *,
    device: str = "cpu",
) -> np.ndarray:
    """Run ``YOLO.embed`` and return L2-normalised feature vectors."""
    from ultralytics import YOLO

    model = YOLO(model_path)
    outputs = model.embed([np.asarray(image.convert("RGB")) for image in images], device=device)
    vectors: list[np.ndarray] = []
    for output in outputs:
        tensor = output.cpu().numpy() if hasattr(output, "cpu") else np.asarray(output)
        vectors.append(np.asarray(tensor, dtype=np.float32).reshape(-1))
    if not vectors:
        return np.empty((0, 0), dtype=np.float32)
    return _normalise(np.stack(vectors))


def search_gallery(
    model_path: str,
    query: Image.Image,
    gallery: list[tuple[str, Image.Image]],
    *,
    top_k: int = 10,
    device: str = "cpu",
) -> dict[str, Any]:
    """Rank gallery images by cosine similarity to the query image."""
    if not gallery:
        raise ValueError("Gallery is empty")
    images = [query, *(image for _, image in gallery)]
    vectors = extract_embeddings(model_path, images, device=device)
    if vectors.size == 0:
        raise ValueError("The model did not return embeddings")

    scores = vectors[1:] @ vectors[0]
    order = np.argsort(-scores)
    items = [
        {
            "index": int(index),
            "name": gallery[index][0],
            "score": round(float(scores[index]), 6),
        }
        for index in order[: max(1, top_k)]
    ]
    return {
        "query": "query",
        "gallerySize": len(gallery),
        "embeddingSize": int(vectors.shape[1]),
        "matches": items,
    }
