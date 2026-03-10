"""
Test embedding generation with debugging.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from src.utils import CLIPProductSearcher

# Configuration
DATA_FOLDER = "data"
IMAGE_FOLDER = "product_images"
EMBEDDINGS_FOLDER = "embeddings"

# Load dataset
df = pd.read_csv(f"{DATA_FOLDER}/electronics_products_price_valid.csv")
print(f"Dataset: {len(df)} products")

# Check images exist  
image_folder_path = Path(IMAGE_FOLDER)
existing_images = set()
for f in image_folder_path.glob("*.jpg"):
    existing_images.add(f.stem)
print(f"Images found: {len(existing_images)}")

# Check if ASINs match
matching = 0
for asin in df['parent_asin']:
    if asin in existing_images:
        matching += 1

print(f"ASINs with images: {matching}")

# Try loading one image manually
test_asin = df.iloc[0]['parent_asin']
test_path = image_folder_path / f"{test_asin}.jpg"
print(f"\nTest image: {test_path}")
print(f"Exists: {test_path.exists()}")

# Try to generate embedding
if test_path.exists():
    print("\nTrying to load CLIP and generate embedding...")
    searcher = CLIPProductSearcher()
    from PIL import Image
    import torch
    
    image = Image.open(test_path).convert("RGB")
    print(f"Image loaded: {image.size}")
    
    with torch.no_grad():
        inputs = searcher.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(searcher.device) for k, v in inputs.items()}
        image_features = searcher.model.get_image_features(**inputs)
    
    embedding = image_features.cpu().numpy().flatten()
    print(f"Embedding shape: {embedding.shape}")
    print(f"Embedding norm: {np.linalg.norm(embedding):.4f}")
