"""
VisualProductSearch — Multimodal visual search pipeline for product identification.

Three-phase pipeline:
  Phase 1 (Index)  : Generate unified multimodal embeddings (image + specs) per product.
  Phase 2 (Search) : Embed query image, retrieve Top-5 candidates via vector similarity.
  Phase 3 (Reason) : Gemini Flash visually inspects query + candidates to return exact match.

Models:
  Embeddings : gemini-embedding-2-preview  (natively multimodal)
  Reasoning  : gemini-2.5-flash-preview    (vision + structured output)

Supported categories: Mobile phone, Laptop, Headphones, Sneakers, Watch, Camera, Glasses.

Usage:
    searcher = VisualProductSearch(api_key="...")
    searcher.index_products(products)
    result = searcher.search(image_bytes)
"""

from __future__ import annotations

import io
import json
import logging
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

import numpy as np
from PIL import Image
from google import genai
from google.genai import types

# ── Constants ─────────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "gemini-embedding-2-preview"
REASONING_MODEL = "gemini-2.0-flash"  # Using the fastest available high-quality model

LOW_SIMILARITY_THRESHOLD = 0.55   # below this → product not in inventory
CONFIDENT_THRESHOLD = 0.65        # above this + HIGH confidence → certain match

# MIME types natively supported by gemini-embedding-2-preview
_EMBEDDING_SUPPORTED_MIMES = {"image/jpeg", "image/png"}

logger = logging.getLogger(__name__)


def _ensure_embedding_compatible(image_bytes: bytes, mime_type: str) -> tuple[bytes, str]:
    """
    Convert image bytes to a format supported by the embedding model.

    gemini-embedding-2-preview only accepts image/jpeg and image/png.
    If the input is in another format (WebP, HEIC, GIF, etc.), convert
    it to JPEG before sending to the API.

    Returns:
        (converted_bytes, converted_mime_type)
    """
    if mime_type in _EMBEDDING_SUPPORTED_MIMES:
        return image_bytes, mime_type

    logger.info("Converting %s → image/jpeg for embedding model compatibility.", mime_type)
    try:
        img = Image.open(io.BytesIO(image_bytes))
        # Convert RGBA / palette images to RGB for JPEG
        if img.mode in ("RGBA", "P", "LA"):
            img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), "image/jpeg"
    except Exception as exc:
        logger.warning("Image conversion failed (%s), sending original bytes: %s", mime_type, exc)
        return image_bytes, mime_type


# ── Data models ───────────────────────────────────────────────────────────────

@dataclass
class Product:
    """A single product in the inventory."""

    id: str
    image_url: str          # URL or local file path
    name: str
    brand: str
    category: str = "Mobile phone"   # Open Images category label
    specs: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] = field(default_factory=list, repr=False)

    def spec_sheet(self) -> str:
        """Structured text representation for embedding interleaving."""
        lines = [
            f"Product ID: {self.id}",
            f"Category: {self.category}",
            f"Product: {self.name}",
            f"Brand: {self.brand}",
        ]
        for key, value in self.specs.items():
            lines.append(f"{key.replace('_', ' ').title()}: {value}")
        return "\n".join(lines)


@dataclass
class SearchResult:
    """Final output of the search pipeline."""

    product: Product
    similarity: float           # cosine similarity score [0, 1]
    rank: int                   # rank among top-K candidates (1 = closest)
    confidence: str             # "HIGH" | "MEDIUM" | "LOW"
    reasoning: str              # Gemini's textual justification
    hardware_signals: dict[str, str] = field(default_factory=dict)

    @property
    def is_confident(self) -> bool:
        return self.confidence == "HIGH" and self.similarity >= CONFIDENT_THRESHOLD

    def __str__(self) -> str:
        return (
            f"[{self.confidence}] #{self.rank} {self.product.name} "
            f"(ID: {self.product.id}, similarity: {self.similarity:.3f})\n"
            f"  → {self.reasoning}"
        )


# ── Exceptions ────────────────────────────────────────────────────────────────

class NoConfidentMatchError(Exception):
    """Raised when the pipeline cannot produce a reliable identification."""


class EmptyIndexError(Exception):
    """Raised when searching against an empty vector store."""


# ── Vector store protocol + implementations ───────────────────────────────────

class VectorStore(Protocol):
    """Interface that any vector store must satisfy."""

    def add(self, product: Product) -> None: ...
    def search(self, query: list[float], top_k: int) -> list[tuple[Product, float]]: ...
    def __len__(self) -> int: ...


class MockVectorStore:
    """
    In-memory vector store backed by NumPy cosine similarity.

    Suitable for demos and unit tests. For production, swap with
    FAISSVectorStore or a managed service (Pinecone, Weaviate, etc.).
    """

    def __init__(self) -> None:
        self._products: list[Product] = []
        self._matrix: Optional[np.ndarray] = None  # normalised row matrix

    def add(self, product: Product) -> None:
        if not product.embedding:
            raise ValueError(f"Product {product.id} has no embedding. Run index_products first.")
        self._products.append(product)
        self._matrix = None  # invalidate cache on next search

    def search(self, query: list[float], top_k: int = 5) -> list[tuple[Product, float]]:
        if not self._products:
            return []

        if self._matrix is None:
            vecs = np.array([p.embedding for p in self._products], dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            self._matrix = vecs / np.where(norms == 0, 1.0, norms)

        q = np.array(query, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        q = q / q_norm if q_norm > 0 else q

        scores: np.ndarray = self._matrix @ q
        top_k = min(top_k, len(self._products))
        top_indices = np.argsort(scores)[::-1][:top_k]

        return [(self._products[int(i)], float(scores[i])) for i in top_indices]

    def __len__(self) -> int:
        return len(self._products)


class FAISSVectorStore:
    """
    FAISS-backed vector store for large-scale production deployments.

    Requires: pip install faiss-cpu   (or faiss-gpu for GPU acceleration)
    Scales to millions of products with sub-millisecond retrieval.
    """

    def __init__(self, embedding_dim: int = 3072) -> None:
        try:
            import faiss  # type: ignore[import]
        except ImportError as e:
            raise ImportError("Install faiss-cpu: pip install faiss-cpu") from e

        self._faiss = faiss
        self._dim = embedding_dim
        # IndexFlatIP = exact inner-product search on L2-normalised vectors ≡ cosine similarity
        self._index = faiss.IndexFlatIP(embedding_dim)
        self._products: list[Product] = []

    def add(self, product: Product) -> None:
        if not product.embedding:
            raise ValueError(f"Product {product.id} has no embedding.")
        vec = np.array([product.embedding], dtype=np.float32)
        self._faiss.normalize_L2(vec)
        self._index.add(vec)
        self._products.append(product)

    def search(self, query: list[float], top_k: int = 5) -> list[tuple[Product, float]]:
        if len(self._products) == 0:
            return []
        q = np.array([query], dtype=np.float32)
        self._faiss.normalize_L2(q)
        top_k = min(top_k, len(self._products))
        scores, indices = self._index.search(q, top_k)
        return [(self._products[int(i)], float(s)) for s, i in zip(scores[0], indices[0]) if i >= 0]

    def __len__(self) -> int:
        return len(self._products)


# ── Main class ────────────────────────────────────────────────────────────────

class VisualProductSearch:
    """
    Multimodal visual search and identification pipeline for products.

    Three-phase architecture:

      Phase 1 — Indexing:
        Each product image is embedded together with its structured spec sheet,
        creating a unified multimodal vector. Interleaving text specs with the
        image improves retrieval accuracy for electronics with similar silhouettes
        (e.g., two black slab phones from different brands).

      Phase 2 — Search:
        The user-uploaded query image is embedded (image-only, RETRIEVAL_QUERY
        task type) and compared against the index via cosine similarity to
        retrieve the Top-K candidates.

      Phase 3 — Reasoning:
        Gemini Flash receives the query image alongside every candidate image and
        its metadata. A hardware-focused prompt instructs the model to examine
        discriminative physical signals (camera module layout, logo position,
        display cutout shape, port types) and return a structured JSON verdict.
        This acts as a visual verification layer that catches embedding
        collisions (e.g., two phones with identical black slabs).

    Args:
        api_key:                    Google AI API key.
        top_k:                      Number of candidates retrieved in Phase 2.
        low_similarity_threshold:   Minimum cosine score to attempt Phase 3.
        confident_threshold:        Minimum cosine score for a HIGH-confidence result.
        vector_store:               Pluggable vector store (MockVectorStore or FAISSVectorStore).
    """

    def __init__(
        self,
        api_key: str,
        top_k: int = 5,
        low_similarity_threshold: float = LOW_SIMILARITY_THRESHOLD,
        confident_threshold: float = CONFIDENT_THRESHOLD,
        vector_store: Optional[VectorStore] = None,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self._store: VectorStore = vector_store or MockVectorStore()
        self._top_k = top_k
        self._low_threshold = low_similarity_threshold
        self._confident_threshold = confident_threshold

    # ── Phase 1: Indexing ──────────────────────────────────────────────────────

    def index_products(self, products: list[Product]) -> None:
        """
        Generate and store unified multimodal embeddings for every product.

        Each embedding is produced by interleaving the product image with its
        spec sheet text. This means the vector encodes both "looks like an
        iPhone 15 Pro" (visual) and "48MP triple camera, titanium frame, A17
        Pro chip" (textual), substantially reducing false-positive retrievals.

        Args:
            products: List of Product objects with valid image_url and specs.

        Side effects:
            Populates product.embedding and adds each product to the vector store.
        """
        total = len(products)
        for i, product in enumerate(products, start=1):
            logger.info("Indexing [%d/%d]: %s", i, total, product.name)
            try:
                image_bytes, mime_type = _load_image(product.image_url)
                product.embedding = self._embed_product(image_bytes, mime_type, product)
                self._store.add(product)
            except Exception as exc:
                logger.error("Failed to index product %s: %s", product.id, exc)
                raise

        logger.info("Indexing complete. Store size: %d", len(self._store))

    def _embed_product(
        self, image_bytes: bytes, mime_type: str, product: Product
    ) -> list[float]:
        """
        Produce a unified multimodal embedding for a single product.

        Content layout (order matters for the model):
            [image] → [spec sheet text]

        Using task_type=RETRIEVAL_DOCUMENT so the embedding is optimised
        for being the indexed side of an asymmetric retrieval pair.
        """
        contents = types.Content(
            parts=[
                types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                types.Part.from_text(text=product.spec_sheet()),
            ]
        )
        response = self._client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=contents,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        return list(response.embeddings[0].values)

    # ── Phase 2: Search ────────────────────────────────────────────────────────

    def search(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
    ) -> SearchResult:
        """
        Run the full three-phase pipeline on a user-uploaded image.

        Args:
            image_bytes: Raw bytes of the uploaded image.
            mime_type:   MIME type string (e.g. "image/jpeg", "image/png").

        Returns:
            SearchResult containing the matched product, similarity score,
            confidence level, and Gemini's hardware reasoning.

        Raises:
            EmptyIndexError:        The vector store has no products.
            NoConfidentMatchError:  No match found above the similarity threshold,
                                    or the reasoning model returned LOW confidence.
        """
        if len(self._store) == 0:
            raise EmptyIndexError("No products indexed. Call index_products() first.")

        # Phase 2a: embed query image (image-only, RETRIEVAL_QUERY task)
        logger.info("Embedding query image...")
        query_embedding = self._embed_query_image(image_bytes, mime_type)

        # Phase 2b: vector similarity → top-K candidates
        logger.info("Retrieving top-%d candidates...", self._top_k)
        candidates = self._store.search(query_embedding, top_k=self._top_k)

        if not candidates:
            raise NoConfidentMatchError("Vector search returned no results.")

        top_score = candidates[0][1]
        logger.info(
            "Top candidate: %s (similarity=%.3f)", candidates[0][0].name, top_score
        )

        if top_score < self._low_threshold:
            raise NoConfidentMatchError(
                f"Best similarity {top_score:.3f} < threshold {self._low_threshold}. "
                "The product is likely not in inventory."
            )

        # Phase 3: reasoning verification
        logger.info("Running visual reasoning for Top-3 choices...")
        return self._reason_match(image_bytes, mime_type, candidates)

    def _embed_query_image(self, image_bytes: bytes, mime_type: str) -> list[float]:
        """Embed a raw user query image with RETRIEVAL_QUERY task type."""
        # Ensure the image is in a format the embedding model supports
        image_bytes, mime_type = _ensure_embedding_compatible(image_bytes, mime_type)
        contents = types.Content(
            parts=[types.Part.from_bytes(data=image_bytes, mime_type=mime_type)]
        )
        response = self._client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=contents,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        return list(response.embeddings[0].values)

    # ── Phase 3: Reasoning ─────────────────────────────────────────────────────

    def _reason_match(
        self,
        query_image_bytes: bytes,
        query_mime_type: str,
        candidates: list[tuple[Product, float]],
    ) -> list[SearchResult]:
        """
        Ask Gemini Flash to visually verify which candidate matches the query.

        Builds a multipart prompt containing:
          - System prompt with analysis instructions and output schema
          - The query image
          - Each candidate image interleaved with its product label

        The model focuses on hardware-invariant structural signals so that
        color variants, skins, and soft cases do not mislead identification.
        """
        dominant_category = candidates[0][0].category if candidates else "product"
        parts: list[types.Part] = [
            _build_reasoning_prompt(candidates, dominant_category),
            types.Part.from_text(text="USER QUERY IMAGE:"),
            types.Part.from_bytes(data=query_image_bytes, mime_type=query_mime_type),
            types.Part.from_text(text="\nCANDIDATE IMAGES:"),
        ]

        for rank, (product, score) in enumerate(candidates, start=1):
            parts.append(
                types.Part.from_text(
                    text=f"\n[Candidate #{rank}] ID={product.id} | {product.name} "
                    f"| similarity={score:.3f}"
                )
            )
            try:
                img_bytes, img_mime = _load_image(product.image_url)
                parts.append(types.Part.from_bytes(data=img_bytes, mime_type=img_mime))
            except Exception as exc:
                logger.warning("Cannot load image for %s: %s", product.id, exc)
                parts.append(types.Part.from_text(text="[image unavailable]"))

        response = self._client.models.generate_content(
            model=REASONING_MODEL,
            contents=types.Content(parts=parts),
        )

        return _parse_reasoning_response(response.text, candidates, self._confident_threshold)


# ── Module-level helpers ───────────────────────────────────────────────────────

def _load_image(url: str) -> tuple[bytes, str]:
    """
    Fetch an image from a URL or local file path.

    Returns:
        (image_bytes, mime_type)
    """
    if url.startswith(("http://", "https://")):
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            mime_type: str = resp.headers.get_content_type() or "image/jpeg"
            return resp.read(), mime_type
    else:
        path = Path(url)
        ext_map = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".webp": "image/webp",
            ".heic": "image/heic",
        }
        mime_type = ext_map.get(path.suffix.lower(), "image/jpeg")
        return path.read_bytes(), mime_type


CATEGORY_VISUAL_DISCRIMINATORS: dict[str, str] = {
    "Mobile phone": """1. CAMERA MODULE — count lenses, arrangement (strip/matrix/island/circular), flash position, LiDAR/ToF presence
2. LOGO — rear brand mark position, style (embossed/text/icon); front earpiece shape, notch/punch-hole/island
3. DISPLAY CUTOUT — full-screen / notch shape / pill Dynamic Island / single punch-hole (center or left)
4. FRAME & BUTTONS — material (titanium/aluminum/polycarbonate), alert slider, shutter button, button count/position
5. PORTS — USB-C vs Lightning vs proprietary; headphone jack presence and position""",

    "Laptop": """1. LID DESIGN — logo placement (center/corner), material finish (aluminum/carbon fiber/plastic), hinge style (standard/360°/cantilever)
2. KEYBOARD & TRACKPAD — key layout (island vs chiclet), function-row type (physical/Touch Bar/OLED strip), trackpad size and position
3. DISPLAY BEZEL — webcam housing (notch/thin bezel/no notch), bezels (thin/thick/asymmetric)
4. PORT ARRAY — left/right side: USB-A count, USB-C/Thunderbolt count, HDMI, SD card, MagSafe vs barrel
5. CHASSIS SHAPE — corner radius, thickness profile, ventilation grill position""",

    "Headphones": """1. EAR CUP SHAPE — round vs oval, size (supra-aural vs circumaural), cup depth
2. HEADBAND — material (leather/fabric/metal arc), adjustment mechanism (slider/notch/stepless), padding style
3. DRIVER HOUSING — grill pattern (mesh/solid/perforated), color accent ring, ANC microphone port positions
4. CABLE & CONNECTIVITY — wired (3.5mm/6.35mm/XLR) vs wireless; cable entry (one-side/both-sides/detachable)
5. BRAND MARKS — logo position on cup or headband, color blocking, distinctive design element""",

    "Sneakers": """1. SOLE PATTERN — outsole tread geometry (herringbone/hexagon/waffle/dots/custom), midsole stack height, heel-toe drop
2. UPPER CONSTRUCTION — material (mesh/leather/suede/knit/synthetic), overlays shape and stitching pattern
3. TOE BOX — shape (rounded/tapered/square), toe cap reinforcement
4. LACING SYSTEM — lace type (flat/round/elastic), eyelet count, lace pattern (standard/skip/decorative)
5. BRAND LOGO POSITION — side stripe/swoosh/three stripes/star; heel tab logo; tongue badge""",

    "Watch": """1. CASE SHAPE — round vs square vs cushion vs tonneau; lug style (integrated/standard/hidden)
2. BEZEL — smooth / coin-edge / unidirectional rotating / bidirectional / fixed with markers; material
3. DIAL LAYOUT — index type (baton/Roman/Arabic), sub-dial count and positions, date window location
4. CROWN & PUSHERS — crown position (3 o'clock/4 o'clock/left side); pusher count and function
5. STRAP/BRACELET — material (oyster/jubilee/rubber/leather/NATO), clasp type, lug width""",

    "Camera": """1. BODY FORM FACTOR — DSLR mirror box hump vs mirrorless flat top vs rangefinder; grip depth
2. LENS MOUNT — bayonet diameter and color markings, mount material
3. TOP PLATE — mode dial layout, shutter dial presence, dedicated ISO dial, viewfinder hump shape
4. BUTTON & DIAL LAYOUT — rear thumb wheel, AF joystick, mode buttons arrangement
5. BRAND & SERIES BADGE — logo position on body, model number engraving location, color accent""",

    "Glasses": """1. FRAME SHAPE — round / rectangular / cat-eye / aviator / browline / geometric
2. BRIDGE STYLE — saddle bridge / keyhole bridge / double bridge / adjustable nose pads
3. TEMPLE DESIGN — straight / cable / spring hinge; temple tip material; hinge type
4. MATERIAL — acetate (pattern/color) vs metal (wire/chunky); frame thickness
5. BRAND MARKS — logo on temple exterior, screws as design elements, signature color combination""",
}

_DEFAULT_VISUAL_DISCRIMINATORS = """1. OVERALL SHAPE — silhouette, proportions, dominant form
2. BRAND MARKS — logo position, style, color
3. MATERIAL & FINISH — surface texture, color blocking, material type
4. DISTINCTIVE FEATURES — any unique design elements visible on this object
5. CONSTRUCTION DETAILS — joints, fastenings, connectors, functional elements"""


def _build_reasoning_prompt(
    candidates: list[tuple[Product, float]],
    category: str,
) -> types.Part:
    """Construct the visual-analyst system prompt for Phase 3, adapted to the object category."""
    discriminators = CATEGORY_VISUAL_DISCRIMINATORS.get(category, _DEFAULT_VISUAL_DISCRIMINATORS)
    candidate_list = "\n".join(
        f"  #{i + 1}. ID={p.id} | {p.name} | Brand: {p.brand} | Category: {p.category}"
        for i, (p, _) in enumerate(candidates)
    )
    prompt = f"""Compare the User Query Image against the Candidate Images listed below. \
Your task is to rank the Top 3 most likely matches based on structural visual features.

CANDIDATES IN THE DATABASE:
{candidate_list}

ANALYSIS PROTOCOL — examine signals in this order of discriminative power:
{discriminators}

RULES:
- You MUST select exactly three product IDs from the candidate list in order of likelihood.
- Ignore: color variations, accessories, lighting conditions, background.
- If two candidates are structurally indistinguishable, choose the one with the higher similarity score.
- Return valid JSON only — no markdown fences, no extra text.

OUTPUT SCHEMA:
{{
  "top_choices": [
    {{
      "product_id": "<id>",
      "confidence": "HIGH | MEDIUM | LOW",
      "reasoning": "<1-2 sentences citing visual evidence>",
      "hardware_signals": {{
        "<signal_key>": "<briefly describe what you see>"
      }}
    }},
    ... (total 3 items)
  ]
}}"""
    return types.Part.from_text(text=prompt)


def _parse_reasoning_response(
    response_text: str,
    candidates: list[tuple[Product, float]],
    confident_threshold: float,
) -> list[SearchResult]:
    """
    Parse the JSON Top-3 choices from the reasoning model.
    """
    cleaned = re.sub(r"```(?:json)?|```", "", response_text).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise NoConfidentMatchError(
            f"Reasoning model returned malformed JSON: {response_text[:300]}"
        ) from exc

    choices = data.get("top_choices", [])
    results = []

    for rank_idx, choice in enumerate(choices, start=1):
        product_id: str = choice.get("product_id")
        confidence: str = choice.get("confidence", "LOW").upper()
        reasoning: str = choice.get("reasoning", "")
        hardware_signals: dict[str, str] = choice.get("hardware_signals", {})

        matched_product = next((p for p, _ in candidates if p.id == product_id), None)
        if matched_product is None:
            continue

        similarity = next(s for p, s in candidates if p.id == product_id)

        results.append(SearchResult(
            product=matched_product,
            similarity=similarity,
            rank=rank_idx,
            confidence=confidence,
            reasoning=reasoning,
            hardware_signals=hardware_signals,
        ))

    return results
