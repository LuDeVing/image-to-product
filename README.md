# ImageToProd - AI-Powered Visual Product Search

ImageToProd is a high-performance visual search engine that maps user-uploaded photos to a catalog of over 550 real-world technology products (Laptops, Cameras, Mobile Accessories, etc.) using Google's Gemini Multimodal Embeddings.

## 🚀 Features

- **Multimodal Search**: Identifies products based on both visual appearance and technical specifications.
- **Large Scale Catalog**: Indexed with 550+ products from the Amazon Berkeley Objects (ABO) dataset.
- **AI Reasoning**: Provides "Visual Evidence" explaining why a specific product was chosen as a match.
- **Fast Execution**: Uses pre-computed embeddings for near-instant search results.

## 🛠️ Tech Stack

- **Backend**: FastAPI (Python)
- **AI Models**: 
  - `gemini-embedding-2-preview` (Multimodal Embeddings)
  - `gemini-2.0-flash` (Visual Reasoning & Decision)
- **Data Source**: Amazon Berkeley Objects (ABO) Dataset
- **UI**: Vanilla HTML/JS with a modern, responsive design.

## 📋 Setup & Installation

### 1. Prerequisites
- Python 3.10+
- A Google Gemini API Key ([Get one here](https://aistudio.google.com/app/apikey))

### 2. Environment Configuration
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_actual_api_key_here
```

### 3. Run the Server
```powershell
python -m uvicorn main:app --host 0.0.0.0 --port 8001 --reload
```

## 🔍 How to Use

1. Open your browser to `http://localhost:8001`.
2. Upload a photo of a gadget (e.g., a laptop, a camera lens, or a phone case).
3. The system will:
   - Generate a vector for your image.
   - Compare it against the 550+ products in `data/products.json`.
   - Show the Top 5 matches with a similarity percentage and AI-generated reasoning.

## 📂 Project Structure

- `main.py`: The FastAPI server and web UI.
- `visual_search.py`: Core logic for embeddings and search comparisons.
- `extract_abo.py`: Tool used to acquire product data from Amazon.
- `generate_embeddings.py`: Tool used to index the catalog.
- `data/`: Contains the product catalogs and pre-computed embeddings.

## 📄 License
This project is for demonstration purposes. Product data is sourced from the Amazon Berkeley Objects dataset.
