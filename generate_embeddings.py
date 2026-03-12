"""
generate_embeddings.py — Pre-compute Gemini embeddings for all catalog products.

Run this ONCE after building your catalog with build_catalog.py or fetch_open_images.py.
Saves products + embeddings to data/products.json so the server loads instantly.

Usage:
    python generate_embeddings.py
    python generate_embeddings.py --catalog data/catalog.json --output data/products.json
    python generate_embeddings.py --limit 100   # embed first 100 products only
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from visual_search import Product, VisualProductSearch

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

API_KEY = os.environ.get("GEMINI_API_KEY", "")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not set. Copy .env.example → .env.")


def load_catalog(catalog_path: str) -> list[dict]:
    """Load products from a catalog JSON built by build_catalog.py."""
    data = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
    # Support both {"products": [...]} and bare [...] formats
    if isinstance(data, list):
        return data
    return data.get("products", [])


def embed_catalog(
    catalog_path: str,
    output_path: str,
    limit: int | None = None,
    delay: float = 0.5,
) -> None:
    products_raw = load_catalog(catalog_path)
    if limit:
        products_raw = products_raw[:limit]

    log.info("Loaded %d products from %s", len(products_raw), catalog_path)

    # Resume support: skip already-embedded products
    existing: dict[str, list[float]] = {}
    if Path(output_path).exists():
        saved = json.loads(Path(output_path).read_text(encoding="utf-8"))
        for p in saved.get("products", []):
            if p.get("embedding"):
                existing[p["id"]] = p["embedding"]
        log.info("Resuming: %d products already embedded, skipping them.", len(existing))

    searcher = VisualProductSearch(api_key=API_KEY)

    results: list[dict] = []
    skipped = 0
    failed = 0

    for i, raw in enumerate(products_raw, 1):
        pid = raw.get("id", "")

        # Reuse existing embedding if available
        if pid in existing:
            results.append({**raw, "embedding": existing[pid]})
            skipped += 1
            continue

        product = Product(
            id=pid,
            image_url=raw.get("image_url", ""),
            name=raw.get("name", ""),
            brand=raw.get("brand", ""),
            category=raw.get("category", "Mobile phone"),
            specs=raw.get("specs", {}),
        )

        log.info("[%d/%d] Embedding: %s", i, len(products_raw), product.name)

        try:
            image_bytes, mime_type = __import__("visual_search")._load_image(product.image_url)
            embedding = searcher._embed_product(image_bytes, mime_type, product)
            results.append({
                "id":        product.id,
                "image_url": product.image_url,
                "name":      product.name,
                "brand":     product.brand,
                "category":  product.category,
                "specs":     product.specs,
                "embedding": embedding,
            })
            log.info("  ✓ dim=%d", len(embedding))
        except Exception as exc:
            log.warning("  ✗ Failed (%s), skipping.", exc)
            # Save without embedding so we don't lose the product
            results.append({**raw, "embedding": []})
            failed += 1

        # Save after every product so a crash doesn't lose progress
        _save(output_path, results)

        time.sleep(delay)

    _save(output_path, results)

    embedded = sum(1 for r in results if r.get("embedding"))
    log.info("\n%s", "=" * 60)
    log.info("Done!  %d embedded  |  %d skipped (cached)  |  %d failed", embedded - skipped, skipped, failed)
    log.info("Saved to %s", output_path)
    log.info("Start the server and it will load these instantly.")


def _save(output_path: str, products: list[dict]) -> None:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(
        json.dumps({"products": products}, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-compute embeddings for product catalog")
    parser.add_argument("--catalog", default="data/catalog.json",  help="Input catalog JSON (from build_catalog.py or fetch_open_images.py)")
    parser.add_argument("--output",  default="data/products.json", help="Output file with embeddings")
    parser.add_argument("--limit",   type=int, default=None,       help="Only embed first N products")
    parser.add_argument("--delay",   type=float, default=0.5,      help="Seconds between API calls (default: 0.5)")
    args = parser.parse_args()

    embed_catalog(args.catalog, args.output, args.limit, args.delay)
