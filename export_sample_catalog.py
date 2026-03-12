"""
export_sample_catalog.py — Export the hardcoded SAMPLE_PRODUCTS from main.py to a catalog JSON.

Use this to generate embeddings for the built-in demo catalog without needing
Open Images or any external dataset.

Usage:
    python export_sample_catalog.py
    python generate_embeddings.py --catalog data/sample_catalog.json --output data/products.json
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

# Import the sample products defined in main.py
from main import SAMPLE_PRODUCTS

catalog = [
    {
        "id":        p.id,
        "image_url": p.image_url,
        "name":      p.name,
        "brand":     p.brand,
        "category":  p.category,
        "specs":     p.specs,
    }
    for p in SAMPLE_PRODUCTS
]

output = Path("data/sample_catalog.json")
output.parent.mkdir(exist_ok=True)
output.write_text(
    json.dumps({"count": len(catalog), "products": catalog}, indent=2, ensure_ascii=False),
    encoding="utf-8",
)

print(f"Exported {len(catalog)} products to {output}")
for cat, count in sorted(
    {p["category"]: sum(1 for x in catalog if x["category"] == p["category"]) for p in catalog}.items()
):
    print(f"  {cat}: {count}")

print("\nNext step:")
print("  python generate_embeddings.py --catalog data/sample_catalog.json --output data/products.json")
