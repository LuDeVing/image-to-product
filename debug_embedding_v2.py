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
name = "AmazonBasics PETG 3D Printer Filament, 1.75mm, 1 kg Spool"

print(f"Loading image: {url}")
r = requests.get(url)
image_bytes = r.content
print(f"Image size: {len(image_bytes)} bytes")

print("Embedding...")
try:
    # TRY 1: Multimodal
    print("Trying multimodal (image + text)...")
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
    print("Success (Multimodal)!")

except Exception as e:
    print(f"Failed Multimodal: {e}")
    
    # TRY 2: Image only
    print("\nTrying image-only...")
    try:
        contents = types.Content(
            parts=[types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")]
        )
        response = client.models.embed_content(
            model="gemini-embedding-2-preview",
            contents=contents,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        print("Success (Image-only)!")
    except Exception as e2:
        print(f"Failed Image-only: {e2}")

    # TRY 3: Text only
    print("\nTrying text-only...")
    try:
        response = client.models.embed_content(
            model="gemini-embedding-2-preview",
            contents=f"Product: {name}",
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        print("Success (Text-only)!")
    except Exception as e3:
        print(f"Failed Text-only: {e3}")
