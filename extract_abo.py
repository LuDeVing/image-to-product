import gzip
import json
import csv
import requests
import os
from pathlib import Path

# URLs for ABO dataset metadata
LISTINGS_URL = "https://amazon-berkeley-objects.s3.amazonaws.com/listings/metadata/listings_0.json.gz"
IMAGES_CSV_GZ_URL = "https://amazon-berkeley-objects.s3.amazonaws.com/images/metadata/images.csv.gz"

TECH_KEYWORDS = {
    'computer', 'laptop', 'camera', 'electronic', 'phone', 'watch', 'mouse', 
    'keyboard', 'headphones', 'tablet', 'monitor', 'controller', 'printer', 
    'microwave', 'toaster', 'kettle', 'television', 'speaker', 'smartphone'
}

def download_file(url, local_path):
    if not os.path.exists(local_path):
        print(f"Downloading {url}...")
        r = requests.get(url, stream=True)
        with open(local_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    return local_path

def main():
    # Ensure data directory exists
    os.makedirs("data", exist_ok=True)
    os.makedirs("tmp", exist_ok=True)
    
    # Download metadata files
    images_csv_gz = download_file(IMAGES_CSV_GZ_URL, "tmp/images.csv.gz")
    listings_gz = download_file(LISTINGS_URL, "tmp/listings_0.json.gz")
    
    # Map image_id to path
    print("Mapping image paths...")
    image_paths = {}
    with gzip.open(images_csv_gz, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            image_paths[r["image_id"]] = r["path"]

    tech_products = []
    print("Filtering listings for tech products...")
    with gzip.open(listings_gz, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            
            # Prefer English name
            name = ""
            for t in obj.get("item_name", []):
                if t.get("language_tag", "").startswith("en"):
                    name = t.get("value")
                    break
            if not name:
                name = (obj.get("item_name") or [{}])[0].get("value", "")
            
            # Brand
            brand = ""
            for b in obj.get("brand", []):
                if b.get("language_tag", "").startswith("en"):
                    brand = b.get("value")
                    break
            if not brand:
                brand = (obj.get("brand") or [{}])[0].get("value", "Generic")
            
            # Product Type
            p_type = (obj.get("product_type") or [{}])[0].get("value", "Other")
            
            # Filter by keywords
            if any(kw in (name + " " + p_type).lower() for kw in TECH_KEYWORDS):
                main_image_id = obj.get("main_image_id", "")
                if main_image_id and main_image_id in image_paths:
                    path = image_paths[main_image_id]
                    # Use official S3 small images for stability
                    image_url = f"https://amazon-berkeley-objects.s3.amazonaws.com/images/small/{path}"
                    
                    # Store specs
                    specs = {
                        "source": "Amazon ABO",
                        "item_id": obj.get("item_id"),
                        "product_type": p_type,
                        "bullet_points": [b.get("value") for b in obj.get("bullet_point", [])]
                    }
                    
                    tech_products.append({
                        "id": f"abo-{obj.get('item_id')}",
                        "name": name,
                        "brand": brand,
                        "category": p_type,
                        "image_url": image_url,
                        "specs": specs
                    })
            
            if len(tech_products) >= 550: # Buffer
                break

    # Save to catalog format
    output_file = "data/open_images_catalog.json"
    catalog = {
        "count": len(tech_products),
        "failed": [],
        "products": tech_products
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(catalog, f, indent=2)
    
    print(f"Successfully saved {len(tech_products)} products to {output_file}")

if __name__ == "__main__":
    main()
