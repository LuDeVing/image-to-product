"""
ImageToProd — FastAPI wrapper around VisualProductSearch.

Endpoints:
  POST /index          Index (or re-index) the product catalog
  POST /search         Upload a query image → get identified phone + reasoning
  GET  /phones         List all indexed products
  GET  /health         Health check
  GET  /               Simple upload UI for manual testing
"""

import os

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, FileResponse
from contextlib import asynccontextmanager
import uvicorn

from visual_search import (
    EmptyIndexError,
    FAISSVectorStore,
    NoConfidentMatchError,
    Product,
    VisualProductSearch,
)

load_dotenv()

API_KEY = os.environ.get("GEMINI_API_KEY", "")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY not set. Copy .env.example → .env.")

USE_FAISS = os.environ.get("USE_FAISS", "false").lower() == "true"
TOP_N = int(os.environ.get("TOP_N", 5))

vector_store = FAISSVectorStore() if USE_FAISS else None
searcher = VisualProductSearch(api_key=API_KEY, top_k=TOP_N, vector_store=vector_store)

# ── Sample catalog (replace / extend with real products) ──────────────────────

SAMPLE_PRODUCTS = [
    # ── Mobile phones (GSMArena CDN + Apple CDN — verified working) ────────────
    Product(
        id="iphone-15-pro",
        image_url="https://store.storeimages.cdn-apple.com/4982/as-images.apple.com/is/iphone-15-pro-finish-select-202309-6-1inch-blacktitanium?wid=5120&hei=2880&fmt=p-jpg",
        name="Apple iPhone 15 Pro",
        brand="Apple",
        category="Mobile phone",
        specs={
            "display": "6.1-inch Super Retina XDR, ProMotion 120Hz",
            "chip": "A17 Pro",
            "cameras": "48MP main + 12MP ultrawide + 12MP 3x telephoto, LiDAR",
            "camera_layout": "triangular 3-lens arrangement in a square island, LiDAR sensor at bottom-right of island, flash at top-right",
            "frame": "Titanium, flat edges, brushed metal texture",
            "connector": "USB-C (USB 3)",
            "display_cutout": "Dynamic Island pill-shaped",
            "action_button": "yes",
        },
    ),
    Product(
        id="samsung-s23-ultra",
        image_url="https://fdn2.gsmarena.com/vv/bigpic/samsung-galaxy-s23-ultra-5g.jpg",
        name="Samsung Galaxy S23 Ultra",
        brand="Samsung",
        category="Mobile phone",
        specs={
            "display": "6.8-inch QHD+ AMOLED, 120Hz LTPO",
            "chip": "Snapdragon 8 Gen 2",
            "cameras": "200MP main + 12MP ultrawide + 10MP 3x + 10MP 10x telephoto",
            "camera_layout": "quad vertical strip, no circular island",
            "frame": "Armor aluminum, flat edges",
            "connector": "USB-C (USB 3.2)",
            "display_cutout": "center punch-hole",
            "s_pen": "built-in S Pen stylus",
        },
    ),
    Product(
        id="pixel-8-pro",
        image_url="https://fdn2.gsmarena.com/vv/bigpic/google-pixel-8-pro.jpg",
        name="Google Pixel 8 Pro",
        brand="Google",
        category="Mobile phone",
        specs={
            "display": "6.7-inch LTPO OLED, 120Hz",
            "chip": "Google Tensor G3",
            "cameras": "50MP main + 48MP ultrawide + 48MP 5x telephoto, temperature sensor",
            "camera_layout": "horizontal metallic bar spanning full width, three lenses in one unified oval cutout",
            "frame": "Polished aluminum, rounded corners",
            "connector": "USB-C",
            "display_cutout": "center punch-hole",
            "extra": "thermometer sensor on rear",
        },
    ),
    Product(
        id="oneplus-12",
        image_url="https://fdn2.gsmarena.com/vv/bigpic/oneplus-12.jpg",
        name="OnePlus 12",
        brand="OnePlus",
        category="Mobile phone",
        specs={
            "display": "6.82-inch LTPO AMOLED, 120Hz",
            "chip": "Snapdragon 8 Gen 3",
            "cameras": "50MP main + 48MP ultrawide + 64MP 3x telephoto, Hasselblad",
            "camera_layout": "circular island top-left with Hasselblad branding",
            "frame": "Aluminum, flat edges",
            "connector": "USB-C (USB 3.2)",
            "display_cutout": "center punch-hole",
            "alert_slider": "yes",
        },
    ),
    Product(
        id="samsung-galaxy-a54",
        image_url="https://fdn2.gsmarena.com/vv/bigpic/samsung-galaxy-a54.jpg",
        name="Samsung Galaxy A54",
        brand="Samsung",
        category="Mobile phone",
        specs={
            "display": "6.4-inch Super AMOLED, 120Hz",
            "chip": "Exynos 1380",
            "cameras": "50MP main + 12MP ultrawide + 5MP macro",
            "camera_layout": "triple vertical strip, no island",
            "frame": "Aluminum, glossy plastic back",
            "connector": "USB-C",
            "display_cutout": "center punch-hole",
        },
    ),
    # ── Laptops (Apple CDN — verified working) ─────────────────────────────────
    Product(
        id="macbook-pro-14-m3",
        image_url="https://store.storeimages.cdn-apple.com/4982/as-images.apple.com/is/mbp14-spacegray-select-202310?wid=904&hei=840&fmt=jpeg",
        name="Apple MacBook Pro 14-inch M3",
        brand="Apple",
        category="Laptop",
        specs={
            "chip": "Apple M3",
            "display": "14.2-inch Liquid Retina XDR, ProMotion 120Hz",
            "lid_design": "aluminum unibody, Apple logo center-lid backlit",
            "keyboard": "Magic Keyboard with Touch ID, no Touch Bar",
            "ports": "3x Thunderbolt 4, HDMI, SD card, MagSafe 3",
            "hinge": "standard 2-hinge, opens to 135 degrees",
            "display_bezel": "notch for 1080p webcam, thin bezels",
        },
    ),
    Product(
        id="macbook-air-m2",
        image_url="https://store.storeimages.cdn-apple.com/4982/as-images.apple.com/is/mba13-midnight-select-202402?wid=904&hei=840&fmt=jpeg",
        name="Apple MacBook Air 13-inch M2",
        brand="Apple",
        category="Laptop",
        specs={
            "chip": "Apple M2",
            "display": "13.6-inch Liquid Retina, no ProMotion",
            "lid_design": "aluminum unibody, Apple logo center-lid, wedge shape",
            "keyboard": "Magic Keyboard with Touch ID, no Touch Bar",
            "ports": "2x Thunderbolt 4, MagSafe 3, 3.5mm jack",
            "hinge": "standard 2-hinge, opens past 135 degrees (lay flat)",
            "display_bezel": "no notch, 1080p webcam top bezel, thin bezels",
        },
    ),
    # ── Headphones (Apple CDN — verified working) ──────────────────────────────
    Product(
        id="apple-airpods-max",
        image_url="https://store.storeimages.cdn-apple.com/4982/as-images.apple.com/is/airpods-max-hero-select-202011?wid=855&hei=645&fmt=jpeg",
        name="Apple AirPods Max",
        brand="Apple",
        category="Headphones",
        specs={
            "type": "over-ear, circumaural",
            "connectivity": "Bluetooth 5.0, Lightning/USB-C for charging",
            "anc": "Active Noise Cancellation, Transparency mode",
            "headband": "mesh canopy, stainless steel arms",
            "ear_cup_shape": "round, rotating magnetic attachment",
            "driver_housing": "anodized aluminum cup, mesh ear cushion",
            "cable_entry": "no 3.5mm, Lightning/USB-C charging port on bottom of headband",
        },
    ),
    Product(
        id="beats-studio-pro",
        image_url="https://store.storeimages.cdn-apple.com/4982/as-images.apple.com/is/MQTP3?wid=1144&hei=1144&fmt=jpeg",
        name="Beats Studio Pro",
        brand="Beats",
        category="Headphones",
        specs={
            "type": "over-ear, circumaural",
            "connectivity": "Bluetooth 5.3, USB-C wired, 3.5mm wired",
            "anc": "Active Noise Cancelling + Transparency mode",
            "headband": "padded faux-leather, metal adjustable arms",
            "ear_cup_shape": "oval, folds flat",
            "driver_housing": "soft leatherette cups, Beats 'b' logo on outer cup",
            "cable_entry": "left cup USB-C + 3.5mm",
        },
    ),
    # ── Sneakers (Nike + Adidas CDN — verified working) ────────────────────────
    Product(
        id="nike-air-force-1-low",
        image_url="https://static.nike.com/a/images/t_PDP_864_v1/f_auto,b_rgb:f5f5f5/b7d9211c-26e7-431a-ac24-b0540fb3c00f/air-force-1-07-shoes-WrLlWX.png",
        name="Nike Air Force 1 '07 Low",
        brand="Nike",
        category="Sneakers",
        specs={
            "sole_pattern": "circular pivot point outsole, classic AF1 tread",
            "midsole": "full-length Air unit, thick cupsole",
            "upper": "full leather, perforated toe box, stitched overlays",
            "toe_box": "rounded, reinforced leather toe cap",
            "lacing": "flat laces, 6 eyelets, metal lace dubraes",
            "logo": "Nike Swoosh side profile, large heel Nike text",
        },
    ),
    Product(
        id="adidas-stan-smith",
        image_url="https://assets.adidas.com/images/h_840,f_auto,q_auto,fl_lossy,c_fill,g_auto/7ed0855435194229a525aad6009a0497_9366/Stan_Smith_Shoes_White_FX5502_01_standard.jpg",
        name="Adidas Stan Smith",
        brand="Adidas",
        category="Sneakers",
        specs={
            "sole_pattern": "flat rubber outsole, minimal tread, herringbone edges",
            "midsole": "thin cupsole, low profile",
            "upper": "smooth leather, perforated 3-stripes on sides",
            "toe_box": "rounded, reinforced toe cap",
            "lacing": "flat laces, 7 eyelets",
            "logo": "Adidas trefoil on tongue, green heel tab, 3-stripe perforations",
        },
    ),
]





# ── Endpoints ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load pre-computed embeddings from phones.json, or fall back to sample catalog."""
    import json
    import logging
    from pathlib import Path

    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("main")

    # Load all available catalogs to merge data
    catalogs = [
        Path("data/phones.json"),
        Path("data/products.json"),
        Path("data/open_images_catalog.json")
    ]
    
    total_loaded = 0
    total_indexed = 0
    
    for catalog_file in catalogs:
        if catalog_file.exists():
            log.info(f"Processing catalog: {catalog_file}")
            try:
                data = json.loads(catalog_file.read_text(encoding="utf-8"))
                raw_products = data.get("products", [])
                
                loaded_this_file = 0
                to_index = []
                
                # Avoid duplicated IDs if multiple catalogs overlap
                existing_loaded_ids = set()
                if hasattr(searcher._store, "_products"):
                    existing_loaded_ids = {prod.id for prod in searcher._store._products}

                for p in raw_products:
                    if p["id"] in existing_loaded_ids:
                        continue

                    emb = p.get("embedding")
                    product = Product(
                        id=p["id"],
                        image_url=p.get("image_url", ""),
                        name=p["name"],
                        brand=p["brand"],
                        category=p.get("category", "Other"),
                        specs=p.get("specs", {}),
                        embedding=emb or [],
                    )
                    
                    if emb:
                        searcher._store.add(product)
                        existing_loaded_ids.add(p["id"])
                        loaded_this_file += 1
                    else:
                        to_index.append(product)

                if loaded_this_file:
                    log.info(f"  ✓ Loaded {loaded_this_file} products (pre-embedded)")
                    total_loaded += loaded_this_file
                
                if to_index:
                    log.info(f"  ... Indexing {len(to_index)} products...")
                    searcher.index_products(to_index)
                    total_indexed += len(to_index)
                    
            except Exception as e:
                log.error(f"  ✗ Failed to load {catalog_file}: {e}")

    log.info(f"Lifespan complete: {total_loaded} pre-loaded, {total_indexed} freshly indexed.")

    if total_loaded == 0 and total_indexed == 0:
        log.info("No pre-computed embeddings found — indexing sample catalog...")
        try:
            searcher.index_products(SAMPLE_PRODUCTS)
        except Exception as exc:
            log.error("Startup indexing failed: %s", exc)

    yield


app = FastAPI(
    title="ImageToProd — Visual Product Search",
    description="Upload a product photo → multimodal embedding search → Gemini visual reasoning → exact match.",
    version="3.0.0",
    lifespan=lifespan,
)


@app.post("/index")
async def index(products: list[dict]):
    """
    Re-index the catalog with a new list of products (JSON body).

    Body example:
    [
      {
        "id": "iphone-16",
        "image_url": "https://...",
        "name": "Apple iPhone 16",
        "brand": "Apple",
        "specs": {"chip": "A18", "cameras": "48MP dual"}
      }
    ]
    """
    try:
        product_objects = [
            Product(
                id=p["id"],
                image_url=p["image_url"],
                name=p["name"],
                brand=p["brand"],
                category=p.get("category", "Mobile phone"),
                specs=p.get("specs", {}),
            )
            for p in products
        ]
        searcher.index_products(product_objects)
        return {"indexed": len(product_objects)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/search")
async def search(file: UploadFile = File(...), top_n: int = TOP_N):
    """
    Upload a phone image and identify it.

    Returns the matched product, similarity score, Gemini's reasoning,
    and the hardware signals used to make the decision.
    """
    ALLOWED = {"image/jpeg", "image/png", "image/webp", "image/heic", "image/gif"}
    mime_type = file.content_type or "image/jpeg"
    if mime_type not in ALLOWED:
        raise HTTPException(status_code=400, detail=f"Unsupported type: {mime_type}")

    image_bytes = await file.read()
    if len(image_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Max image size is 20 MB.")

    try:
        results = searcher.search(image_bytes, mime_type=mime_type)
    except EmptyIndexError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except NoConfidentMatchError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return {
        "matches": [
            {
                "id": r.product.id,
                "name": r.product.name,
                "brand": r.product.brand,
                "category": r.product.category,
                "specs": r.product.specs,
                "image_url": f"/product-image/{r.product.id}" if r.product.image_url.startswith(("C:", "/")) else r.product.image_url,
                "similarity": r.similarity,
                "confidence": r.confidence,
                "reasoning": r.reasoning,
                "hardware_signals": r.hardware_signals,
            }
            for r in results
        ]
    }


@app.get("/products")
async def list_products():
    """List all products currently in the vector index."""
    store = searcher._store
    products = store._products if hasattr(store, "_products") else []
    return {
        "count": len(products),
        "products": [
            {
                "id": p.id, 
                "name": p.name, 
                "brand": p.brand, 
                "category": p.category, 
                "specs": p.specs,
                "image_url": f"/product-image/{p.id}" if p.image_url.startswith(("C:", "/")) else p.image_url
            }
            for p in products
        ],
    }

@app.get("/product-image/{product_id}")
async def get_product_image(product_id: str):
    """Serve local images for products."""
    store = searcher._store
    products = store._products if hasattr(store, "_products") else []
    product = next((p for p in products if p.id == product_id), None)
    
    if not product or not product.image_url:
        raise HTTPException(status_code=404, detail="Product or image not found")
        
    path = Path(product.image_url)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Image file not found: {product.image_url}")
        
    return FileResponse(path)


@app.get("/health")
async def health():
    """Health check endpoint."""
    store = searcher._store
    count = len(store._products) if hasattr(store, "_products") else len(store)
    return {
        "status": "ok",
        "products_indexed": count,
        "vector_store": type(store).__name__,
        "embedding_model": "gemini-embedding-2-preview",
        "reasoning_model": "gemini-2.0-flash",
    }


@app.get("/", response_class=HTMLResponse)
async def root():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ImageToProd — Visual Intelligence</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;800&display=swap" rel="stylesheet">
  <style>
    :root {
      --primary: #6366f1;
      --primary-hover: #4f46e5;
      --bg: #0f172a;
      --card-bg: rgba(30, 41, 59, 0.7);
      --border: rgba(255, 255, 255, 0.1);
      --text: #f8fafc;
      --text-muted: #94a3b8;
      --success: #10b981;
      --warning: #f59e0b;
      --danger: #ef4444;
    }

    * { box-sizing: border-box; }
    body {
      font-family: 'Inter', sans-serif;
      margin: 0;
      padding: 0;
      background: var(--bg);
      background-image: 
        radial-gradient(at 0% 0%, rgba(99, 102, 241, 0.15) 0, transparent 50%),
        radial-gradient(at 100% 100%, rgba(139, 92, 246, 0.15) 0, transparent 50%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
    }

    header {
      width: 100%;
      padding: 60px 20px 40px;
      text-align: center;
    }

    h1 {
      font-family: 'Outfit', sans-serif;
      font-size: 3.5rem;
      font-weight: 800;
      margin: 0;
      background: linear-gradient(to right, #fff, #94a3b8);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      letter-spacing: -0.02em;
    }

    p.tagline {
      font-size: 1.2rem;
      color: var(--text-muted);
      margin: 12px 0 0;
      font-weight: 300;
    }

    .container {
      width: 100%;
      max-width: 1100px;
      padding: 0 20px 80px;
    }

    .upload-section {
      background: var(--card-bg);
      backdrop-filter: blur(12px);
      border: 1px solid var(--border);
      border-radius: 24px;
      padding: 40px;
      text-align: center;
      margin-bottom: 40px;
      box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5);
      transition: all 0.3s ease;
    }

    .upload-section:hover {
      border-color: rgba(99, 102, 241, 0.4);
    }

    .drop-zone {
      border: 2px dashed rgba(255, 255, 255, 0.2);
      border-radius: 16px;
      padding: 40px 20px;
      cursor: pointer;
      transition: all 0.2s;
      position: relative;
    }

    .drop-zone:hover {
      background: rgba(255, 255, 255, 0.05);
      border-color: var(--primary);
    }

    .drop-zone svg {
      width: 48px;
      height: 48px;
      color: var(--primary);
      margin-bottom: 16px;
    }

    input[type=file] {
      position: absolute;
      width: 100%;
      height: 100%;
      top: 0;
      left: 0;
      opacity: 0;
      cursor: pointer;
    }

    button#analyze-btn {
      background: var(--primary);
      color: white;
      border: none;
      padding: 16px 40px;
      border-radius: 12px;
      font-size: 1.1rem;
      font-weight: 600;
      cursor: pointer;
      margin-top: 24px;
      transition: all 0.2s;
      box-shadow: 0 10px 15px -3px rgba(99, 102, 241, 0.3);
    }

    button#analyze-btn:hover {
      background: var(--primary-hover);
      transform: translateY(-2px);
      box-shadow: 0 20px 25px -5px rgba(99, 102, 241, 0.4);
    }

    button#analyze-btn:disabled {
      opacity: 0.5;
      cursor: not-allowed;
      transform: none;
    }

    .loading {
      display: none;
      margin: 30px auto;
    }

    .spinner {
      width: 40px;
      height: 40px;
      border: 4px solid rgba(255, 255, 255, 0.1);
      border-top-color: var(--primary);
      border-radius: 50%;
      animation: spin 1s linear infinite;
    }

    @keyframes spin { to { transform: rotate(360deg); } }

    #results-area {
      display: none;
      animation: fadeIn 0.5s ease-out;
    }

    @keyframes fadeIn { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }

    .comparison-grid {
      display: grid;
      grid-template-columns: 1fr 2fr;
      gap: 30px;
    }

    @media (max-width: 850px) {
      .comparison-grid { grid-template-columns: 1fr; }
    }

    .preview-card, .match-card {
      background: var(--card-bg);
      backdrop-filter: blur(12px);
      border: 1px solid var(--border);
      border-radius: 24px;
      overflow: hidden;
      box-shadow: 0 10px 30px rgba(0,0,0,0.3);
    }

    .preview-card h3, .results-header h3 {
      font-family: 'Outfit', sans-serif;
      margin: 0;
      padding: 20px 24px;
      background: rgba(255,255,255,0.03);
      border-bottom: 1px solid var(--border);
    }

    .img-container {
      width: 100%;
      aspect-ratio: 4/3;
      overflow: hidden;
      background: #000;
      display: flex;
      align-items: center;
      justify-content: center;
    }

    .img-container img {
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
    }

    .match-list {
      display: flex;
      flex-direction: column;
      gap: 24px;
    }

    .match-card {
      display: flex;
      height: 280px;
      position: relative;
    }

    @media (max-width: 600px) {
      .match-card { flex-direction: column; height: auto; }
      .match-card .img-container { width: 100%; height: 200px; }
    }

    .match-card .img-container {
      width: 35%;
      height: 100%;
      border-right: 1px solid var(--border);
    }

    .match-content {
      flex: 1;
      padding: 24px;
      display: flex;
      flex-direction: column;
    }

    .rank-badge {
      position: absolute;
      top: 12px;
      left: 12px;
      background: var(--primary);
      color: white;
      padding: 4px 12px;
      border-radius: 8px;
      font-weight: 700;
      font-size: 0.8rem;
      z-index: 10;
    }

    .match-header {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      margin-bottom: 8px;
    }

    .match-title {
      font-family: 'Outfit', sans-serif;
      font-size: 1.4rem;
      font-weight: 700;
      margin: 0;
    }

    .similarity {
      font-weight: 700;
      color: var(--primary);
      font-size: 1.1rem;
    }

    .meta {
      display: flex;
      gap: 8px;
      margin-bottom: 16px;
    }

    .badge {
      padding: 4px 10px;
      border-radius: 6px;
      font-size: 0.75rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }

    .cat-badge { background: rgba(148, 163, 184, 0.1); color: #94a3b8; }
    .conf-badge.HIGH { background: rgba(16, 185, 129, 0.15); color: #10b981; }
    .conf-badge.MEDIUM { background: rgba(245, 158, 11, 0.15); color: #f59e0b; }
    .conf-badge.LOW { background: rgba(239, 68, 68, 0.15); color: #ef4444; }

    .reasoning {
      font-size: 0.95rem;
      line-height: 1.5;
      color: #cbd5e1;
      font-style: italic;
      margin-bottom: 16px;
      flex-grow: 1;
    }

    .signals-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }

    .signal-item {
      font-size: 0.8rem;
      background: rgba(255,255,255,0.05);
      padding: 6px 12px;
      border-radius: 8px;
      color: var(--text-muted);
      border: 1px solid rgba(255,255,255,0.05);
    }

    .signal-item b { color: #f8fafc; margin-right: 4px; }

    .specs-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 16px;
    }

    .spec-tag {
      font-size: 0.7rem;
      background: rgba(99, 102, 241, 0.1);
      color: #a5b4fc;
      padding: 3px 8px;
      border-radius: 4px;
      border: 1px solid rgba(99, 102, 241, 0.2);
    }

  </style>
</head>
<body>
  <header>
    <h1>Visual Intelligence</h1>
    <p class="tagline">Multimodal Product Identification & Reasoning</p>
  </header>

  <div class="container">
    <div class="upload-section">
      <div class="drop-zone" id="drop-zone">
        <svg fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
          <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12"></path>
        </svg>
        <p style="font-size: 1.2rem; font-weight: 500; margin-bottom: 8px;">Upload or Drag & Drop Product Image</p>
        <p style="color: var(--text-muted); font-size: 0.9rem;">Supporting Mobile, Laptop, Headphones, Sneakers & more</p>
        <input type="file" id="file-input" accept="image/*">
      </div>
      <button id="analyze-btn">Analyze Visual Features</button>
      
      <div class="loading" id="loader">
        <div class="spinner"></div>
        <p style="margin-top: 15px; color: var(--primary);">Running Multimodal Reasoning...</p>
      </div>
    </div>

    <div id="results-area">
      <div class="comparison-grid">
        <div class="query-col">
          <div class="preview-card">
            <h3>Query Image</h3>
            <div class="img-container">
              <img id="query-preview" src="" alt="Query">
            </div>
            <div style="padding: 20px; color: var(--text-muted); font-size: 0.9rem;">
              The system analyzes the pixels against the indexed vector space and then performs visual verification using Gemini Flash.
            </div>
          </div>
        </div>
        
        <div class="results-col">
          <div class="match-list" id="match-list">
            <!-- Matches populated here -->
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    const fileInput = document.getElementById('file-input');
    const analyzeBtn = document.getElementById('analyze-btn');
    const dropZone = document.getElementById('drop-zone');
    const preview = document.getElementById('query-preview');
    const resultsArea = document.getElementById('results-area');
    const matchList = document.getElementById('match-list');
    const loader = document.getElementById('loader');

    fileInput.addEventListener('change', (e) => {
      const file = e.target.files[0];
      if (file) {
        const reader = new FileReader();
        reader.onload = (e) => {
          preview.src = e.target.result;
          resultsArea.style.display = 'none';
        };
        reader.readAsDataURL(file);
      }
    });

    analyzeBtn.addEventListener('click', async () => {
      const file = fileInput.files[0];
      if (!file) { alert('Please select an image first.'); return; }

      analyzeBtn.disabled = true;
      loader.style.display = 'block';
      resultsArea.style.display = 'none';

      const formData = new FormData();
      formData.append('file', file);

      try {
        const response = await fetch('/search', { method: 'POST', body: formData });
        const data = await response.json();

        if (!response.ok) throw new Error(data.detail || 'Search failed');

        renderResults(data.matches);
      } catch (err) {
        alert(err.message);
      } finally {
        analyzeBtn.disabled = false;
        loader.style.display = 'none';
      }
    });

    function renderResults(matches) {
      matchList.innerHTML = '';
      matches.forEach((m, idx) => {
        const card = document.createElement('div');
        card.className = 'match-card';
        
        const signals = Object.entries(m.hardware_signals || {})
          .map(([k, v]) => `<div class="signal-item"><b>${k}:</b> ${v}</div>`)
          .join('');

        const specs = Object.entries(m.specs || {})
          .map(([k, v]) => `<div class="spec-tag">${k.replace(/_/g, ' ')}: ${v}</div>`)
          .join('');

        card.innerHTML = `
          <div class="rank-badge">Choice #${idx + 1}</div>
          <div class="img-container">
            <img src="${m.image_url}" alt="${m.name}" onerror="this.src='https://via.placeholder.com/400x300?text=No+Image'">
          </div>
          <div class="match-content">
            <div class="match-header">
              <h4 class="match-title">${m.name}</h4>
              <span class="similarity">${(m.similarity * 100).toFixed(1)}% Match</span>
            </div>
            <div class="meta">
              <span class="badge cat-badge">${m.category}</span>
              <span class="badge conf-badge ${m.confidence}">${m.confidence} Confidence</span>
            </div>
            <div class="reasoning">"${m.reasoning}"</div>
            <div class="specs-grid">
              ${specs}
            </div>
            <div class="signals-bar">
              <p style="width: 100%; margin: 8px 0 4px; font-size: 0.75rem; color: var(--primary); font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;">AI Physical Evidence:</p>
              ${signals}
            </div>
          </div>
        `;
        matchList.appendChild(card);
      });
      resultsArea.style.display = 'block';
      resultsArea.scrollIntoView({ behavior: 'smooth' });
    }
  </script>
</body>
</html>"""


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
