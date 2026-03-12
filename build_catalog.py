"""
build_catalog.py — Build a phone product catalog from a Kaggle phone specs CSV.

Constructs GSMArena image URLs directly from brand/model names (no scraping).
Verifies each URL exists with a fast HEAD request.
Outputs a JSON file ready for generate_embeddings.py.

Usage:
    python build_catalog.py --csv mobile.csv --output data/catalog.json
    python build_catalog.py --csv mobile.csv --output data/catalog.json --limit 100
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from pathlib import Path

import pandas as pd
import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
}

GSMARENA_CDN = "https://fdn2.gsmarena.com/vv/bigpic/{slug}.jpg"


# ── Helpers ───────────────────────────────────────────────────────────────────

def slugify(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text))
    text = re.sub(r"[^\w\s-]", "", text.lower())
    text = re.sub(r"[\s_]+", "-", text)
    return text.strip("-")


def get_base_model(model: str) -> str:
    """Strip regional/variant suffixes to get the core model name."""
    # Step 1: strip trailing variant/region suffixes
    model = re.sub(
        r"\s+(LTE-A|TD-LTE|LTE|5G|4G|3G|Dual SIM|Single SIM|LATAM|EMEA|APAC|AM|EU|US|IN|CN|JP|KR)\b.*$",
        "",
        model,
        flags=re.IGNORECASE,
    )
    # Step 2: strip trailing internal codes with 3+ digits (e.g. H3321, CPH1605) but NOT short ones like L2, K9, XA2
    model = re.sub(r"\s+[A-Z]{1,3}\d{3,}\w*$", "", model)
    # Step 3: strip leading internal model codes (e.g. LMX210NMW, V300S before marketing name)
    model = re.sub(r"^[A-Z][A-Z\d]{3,}\s+", "", model)
    return model.strip()


def gsmarena_image_url(brand: str, model: str) -> str | None:
    """
    Construct and verify a GSMArena CDN image URL.

    GSMArena uses two patterns:
        https://fdn2.gsmarena.com/vv/bigpic/{slug}.jpg
        https://fdn2.gsmarena.com/vv/bigpic/{slug}-.jpg
    """
    brand_slug = slugify(brand)
    model_slug = slugify(model)
    base = f"{brand_slug}-{model_slug}"

    # Try multiple slug candidates, each in both URL patterns
    slug_candidates = [
        base,
        re.sub(r"-\d{4}$", "", base),          # without trailing year
        re.sub(r"-(plus|pro|ultra)$", "", base), # without common suffixes
    ]

    for slug in dict.fromkeys(slug_candidates):
        for url in [GSMARENA_CDN.format(slug=slug), GSMARENA_CDN.format(slug=slug + "-")]:
            try:
                r = requests.head(url, headers=HEADERS, timeout=6, allow_redirects=True)
                if r.status_code == 200:
                    return url
            except requests.RequestException:
                pass

    return None


# ── Main ──────────────────────────────────────────────────────────────────────

def build_catalog(
    csv_path: str,
    output_path: str,
    limit: int | None = None,
    category: str = "Mobile phone",
) -> None:
    print(f"Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"Total rows: {len(df)}")

    df["_base_model"] = df["Model"].apply(get_base_model)
    df_unique = df.drop_duplicates(subset=["Brand", "_base_model"]).reset_index(drop=True)
    print(f"Unique phone models after deduplication: {len(df_unique)}")

    if limit:
        df_unique = df_unique.head(limit)
        print(f"Limiting to first {limit} models.")

    products: list[dict] = []
    failed: list[str] = []

    for i, (_, row) in enumerate(df_unique.iterrows(), 1):
        brand      = str(row.get("Brand", "")).strip()
        base_model = str(row.get("_base_model", "")).strip()
        name       = f"{brand} {base_model}"
        product_id = slugify(f"{brand}-{base_model}")

        print(f"[{i}/{len(df_unique)}] {name}", end=" ... ", flush=True)

        def val(col: str) -> str | None:
            v = row.get(col)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                return None
            s = str(v).strip()
            return s if s and s.lower() != "nan" else None

        specs: dict[str, str] = {}
        for spec_key, csv_col in {
            "os":              "Operating System",
            "cpu":             "CPU",
            "ram":             "RAM Capacity (converted)",
            "display_size_mm": "Display Diagonal",
            "resolution":      "Resolution",
            "display_type":    "Display Type",
            "display_refresh": "Display Refresh Rate",
            "pixel_density":   "Pixel Density",
            "main_camera_mp":  "Cam1_mp",
            "front_camera_mp": "Cam2_mp",
            "aperture":        "Aperture (W)",
            "video":           "Video Recording",
            "battery_mah":     "Nominal Battery Capacity",
            "weight_g":        "Mass",
            "dimensions":      "Dimensions",
            "bluetooth":       "Bluetooth",
            "usb":             "USB Connector",
            "storage_gb":      "Memory Capacity",
        }.items():
            v = val(csv_col)
            if v:
                specs[spec_key] = v

        image_url = gsmarena_image_url(brand, base_model)

        if image_url:
            print("OK")
            products.append({
                "id":        product_id,
                "image_url": image_url,
                "name":      name,
                "brand":     brand,
                "category":  category,
                "specs":     specs,
            })
        else:
            print("no image")
            failed.append(name)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(
        json.dumps({"count": len(products), "failed": len(failed), "products": products},
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n{'='*60}")
    print(f"Done!  {len(products)} products with images  |  {len(failed)} failed")
    if failed:
        print("No image found for:")
        for n in failed[:15]:
            print(f"  - {n}")
        if len(failed) > 15:
            print(f"  ... and {len(failed) - 15} more")
    print(f"Saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",      required=True)
    parser.add_argument("--output",   default="data/catalog.json")
    parser.add_argument("--limit",    type=int, default=None)
    parser.add_argument("--category", default="Mobile phone",
                        help="Open Images category label for all products in this CSV")
    args = parser.parse_args()

    build_catalog(args.csv, args.output, args.limit, args.category)
