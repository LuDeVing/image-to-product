from google import genai
from google.genai import types
import os
from dotenv import load_dotenv
import requests
import io

load_dotenv()
API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY)

# One of the failing items
url = "https://m.media-amazon.com/image/I/81sh9RkEnpL.jpg"
name = "AmazonBasics PETG 3D Printer Filament, 1.75mm, 1 kg Spool 1.75mm AMG10528516-10"

print(f"Loading image: {url}")
r = requests.get(url)
image_bytes = r.content

print("Embedding...")
try:
    contents = types.Content(
        parts=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            types.Part.from_text(text=f"Product: {name}"),
        ]
    )
    response = client.models.embed_content(
        model="gemini-embedding-2-preview",
        contents=contents,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    print("Success!")
    print(f"Dim: {len(response.embeddings[0].values)}")
except Exception as e:
    print(f"Failed: {e}")
