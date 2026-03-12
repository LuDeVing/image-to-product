"""
fetch_open_images.py — Download Open Images v7 samples and build a catalog JSON.

Uses FiftyOne to download images per category from Open Images v7 validation split.
Outputs data/open_images_catalog.json ready for generate_embeddings.py.

Dependencies:
    pip install fiftyone

Usage:
    python fetch_open_images.py
    python fetch_open_images.py --categories "Laptop,Headphones,Sneakers" --per-class 20
    python fetch_open_images.py --output data/my_catalog.json --images-dir data/open_images
    python fetch_open_images.py --split train --per-class 100
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

# Open Images v7 display labels — must match the dataset's exact label names (case-sensitive)
# Run `import fiftyone.utils.openimages as oiu; print(oiu.get_classes())` to list all valid names.
DEFAULT_CATEGORIES: list[str] = [
    "Mobile phone",
    "Laptop",
    "Headphones",
    "Footwear",   # "Sneakers" is not a valid OI label; use "Footwear" or "Shoe"
    "Watch",
    "Camera",
    "Glasses",
]


def download_category(
    category: str,
    images_dir: str,
    per_class: int = 25,
    split: str = "validation",
    client: genai.Client | None = None,
) -> list[dict]:
    """
    Download `per_class` images for `category` from Open Images v7.

    Returns a list of product dicts ready for catalog JSON.
    """
    try:
        import fiftyone as fo
        import fiftyone.zoo as foz
    except ImportError:
        raise ImportError(
            "fiftyone is required: pip install fiftyone\n"
            "Note: fiftyone installs PyTorch and other heavy dependencies."
        )

    slug = category.lower().replace(" ", "_")
    local_dir = Path(images_dir) / slug
    local_dir.mkdir(parents=True, exist_ok=True)

    log.info("  Downloading via FiftyOne (split=%s, max=%d)...", split, per_class)

    # Use a unique dataset_name per category+split to avoid cross-category cache collisions.
    # Do NOT pass dataset_dir — FiftyOne passes it internally and a duplicate kwarg causes an error.
    dataset_name = f"oi-{slug}-{split}"
    if fo.dataset_exists(dataset_name):
        fo.delete_dataset(dataset_name)

    dataset = foz.load_zoo_dataset(
        "open-images-v7",
        split=split,
        label_types=["detections"],
        classes=[category],
        max_samples=per_class,
        dataset_name=dataset_name,
        only_matching=True,
    )

    products: list[dict] = []
    for sample in dataset:
        image_path = sample.filepath
        if not Path(image_path).exists():
            log.warning("  Image file missing: %s", image_path)
            continue

        oi_id = Path(image_path).stem  # Open Images image ID (e.g. "0a1b2c3d4e5f6789")

        if client:
            log.info("    AI Enriching: %s...", category)
            enrichment = auto_describe_image(image_path, category, client)
            name = enrichment.get("name", f"{category} ({oi_id[:8]})")
            brand = enrichment.get("brand", "Unknown")
            # Merge visual specs with basic dataset info
            final_specs = {
                "source": "Open Images v7",
                "split": split,
                "image_id": oi_id,
                **enrichment.get("visual_specs", {})
            }
        else:
            name = f"{category} ({oi_id[:8]})"
            brand = "Unknown"
            final_specs = {
                "source": "Open Images v7",
                "split": split,
                "image_id": oi_id,
            }

        products.append({
            "id": f"{slug}-{oi_id}",
            "image_url": str(Path(image_path).resolve()),
            "name": name,
            "brand": brand,
            "category": category,
            "specs": final_specs,
        })

    # Clean up in-memory dataset to free resources
    fo.delete_dataset(dataset.name)

    return products


def build_open_images_catalog(
    categories: list[str],
    images_dir: str,
    output_path: str,
    per_class: int,
    split: str,
    enrich: bool = False,
) -> None:
    all_products: list[dict] = []
    failed_categories: list[str] = []

    client = None
    if enrich:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            log.error("GEMINI_API_KEY not found in .env. Skipping enrichment.")
            enrich = False
        else:
            client = genai.Client(api_key=api_key)

    for cat in categories:
        log.info("\n[%s] Downloading %d images...", cat, per_class)
        try:
            products = download_category(cat, images_dir, per_class, split, client)
            all_products.extend(products)
            log.info("  -> %d products added", len(products))
        except Exception as exc:
            log.error("  -> FAILED: %s", exc)
            failed_categories.append(cat)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(
        json.dumps(
            {
                "count":    len(all_products),
                "failed":   failed_categories,
                "products": all_products,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    log.info("\n%s", "=" * 60)
    log.info(
        "Catalog saved: %d products across %d categories",
        len(all_products),
        len(categories) - len(failed_categories),
    )
    if failed_categories:
        log.warning("Failed categories: %s", ", ".join(failed_categories))
    log.info("Output: %s", output_path)
    log.info(
        "Next step: python generate_embeddings.py --catalog %s --output data/products.json",
        output_path,
    )


def auto_describe_image(image_path: str, category: str, client: genai.Client) -> dict:
    """Use Gemini Flash to generate rich metadata for a product image."""
    try:
        path = Path(image_path)
        img_bytes = path.read_bytes()
        mime_type = "image/jpeg" if path.suffix.lower() in [".jpg", ".jpeg"] else "image/png"

        prompt = f"""Analyze this image of a {category}. 
Return a JSON object with:
1. "name": A specific product name (e.g., "Apple iPhone 15 Pro" instead of just "Mobile phone"). If the brand is visible, use it.
2. "brand": The brand name if visible, otherwise "Generic".
3. "visual_specs": A dictionary of 5-8 key physical characteristics visible in the image (e.g., "color", "material", "camera_count", "keyboard_layout", "logo_position").

Return ONLY valid JSON."""

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                types.Part.from_text(text=prompt)
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
            )
        )
        # Handle potential empty or malformed response
        text = response.text.strip()
        if not text:
            return {}
        
        data = json.loads(text)
        # If the model wraps the object in a list, take the first item
        if isinstance(data, list) and len(data) > 0:
            data = data[0]
        
        if not isinstance(data, dict):
            return {}
            
        return data
    except Exception as e:
        log.warning("      AI Enrichment failed for %s: %s", image_path, e)
        return {}
    finally:
        # Small delay to avoid hitting rate limits too fast during batch processing
        time.sleep(0.2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download Open Images v7 samples and build catalog.json"
    )
    parser.add_argument(
        "--categories",
        default=",".join(DEFAULT_CATEGORIES),
        help="Comma-separated Open Images category names (case-sensitive)",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=25,
        help="Number of images to download per category (default: 25)",
    )
    parser.add_argument(
        "--split",
        default="validation",
        choices=["train", "validation", "test"],
        help="Open Images dataset split to use (default: validation)",
    )
    parser.add_argument(
        "--images-dir",
        default="data/open_images",
        help="Directory to save downloaded images (default: data/open_images)",
    )
    parser.add_argument(
        "--output",
        default="data/open_images_catalog.json",
        help="Output catalog JSON path (default: data/open_images_catalog.json)",
    )
    parser.add_argument(
        "--enrich",
        action="store_true",
        help="Use Gemini to automatically generate names, brands, and visual specs",
    )
    args = parser.parse_args()

    build_open_images_catalog(
        categories=[c.strip() for c in args.categories.split(",") if c.strip()],
        images_dir=args.images_dir,
        output_path=args.output,
        per_class=args.per_class,
        split=args.split,
        enrich=args.enrich,
    )
