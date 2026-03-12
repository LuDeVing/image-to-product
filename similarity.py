"""Cosine similarity search against pre-computed phone embeddings."""

import json
import numpy as np
from pathlib import Path


class PhoneSearchIndex:
    def __init__(self, data_path: str = "data/phones.json"):
        self.phones: list[dict] = []
        self.embeddings: np.ndarray | None = None
        self._load(data_path)

    def _load(self, path: str):
        data_file = Path(path)
        if not data_file.exists():
            raise FileNotFoundError(f"Embeddings file not found: {path}")

        with open(data_file) as f:
            data = json.load(f)

        phones = data.get("phones", [])
        if not phones:
            raise ValueError(
                "No phone embeddings found in data/phones.json. "
                "Run generate_embeddings.py first."
            )

        self.phones = phones
        vectors = np.array([p["embedding"] for p in phones], dtype=np.float32)
        # Pre-normalize for fast cosine similarity
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        self.embeddings = vectors / np.where(norms == 0, 1, norms)

    def search(self, query_embedding: list[float], top_n: int = 5) -> list[dict]:
        vec = np.array(query_embedding, dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        scores = self.embeddings @ vec  # cosine similarity for all phones at once
        top_indices = np.argsort(scores)[::-1][:top_n]

        results = []
        for rank, idx in enumerate(top_indices, start=1):
            phone = self.phones[int(idx)]
            results.append({
                "rank": rank,
                "name": phone["name"],
                "description": phone.get("description", ""),
                "similarity": round(float(scores[idx]), 4),
                "similarity_pct": f"{float(scores[idx]) * 100:.1f}%",
            })
        return results
