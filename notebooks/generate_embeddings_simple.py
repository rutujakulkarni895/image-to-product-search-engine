"""
Generate CLIP embeddings for all products in the dataset.
Direct approach using CLIP model directly - processes all available images.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# Configuration
DATA_FOLDER = "data"
IMAGE_FOLDER = "product_images"
EMBEDDINGS_FOLDER = "embeddings"
EMBEDDINGS_FILE = f"{EMBEDDINGS_FOLDER}/image_embeddings.npy"
PRODUCTS_FILE = f"{DATA_FOLDER}/products_with_embeddings.csv"

# Create embeddings folder if it doesn't exist
Path(EMBEDDINGS_FOLDER).mkdir(exist_ok=True)

print("=" * 60)
print("CLIP Embedding Generation")
print("=" * 60)

# Load dataset
print("\n[1/5] Loading dataset...")
df = pd.read_csv(f"{DATA_FOLDER}/electronics_products_price_valid.csv")
print(f"Total products in dataset: {len(df)}")

# Load CLIP model
print("\n[2/5] Loading CLIP model...")
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
model.to(device)
model.eval()

# Get image folder path (absolute to avoid issues)
image_folder_path = Path(IMAGE_FOLDER).resolve()
print(f"\nImage folder: {image_folder_path}")
print(f"Folder exists: {image_folder_path.exists()}")

# Generate embeddings
print("\n[3/5] Generating embeddings for products with images...")
embeddings = []
valid_products = []

for idx, (_, row) in enumerate(df.iterrows()):
    if (idx + 1) % 500 == 0:
        print(f"  Processed {idx + 1}/{len(df)} products. Valid: {len(embeddings)}")
    
    asin = row["parent_asin"]
    image_path = image_folder_path / f"{asin}.jpg"
    
    # Check if image exists
    if not image_path.exists():
        continue
    
    try:
        # Load image
        image = Image.open(image_path).convert("RGB")
        
        # Generate embedding using vision model
        with torch.no_grad():
            inputs = processor(images=image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            # Use vision_model to get pooled output (768-dim for ViT-B/32)
            vision_outputs = model.vision_model(**inputs, return_dict=True)
            embedding = vision_outputs.pooler_output[0].cpu().numpy()
        
        # Normalize embedding
        embedding = embedding / np.linalg.norm(embedding)
        
        embeddings.append(embedding)
        valid_products.append(row)
        
    except Exception as e:
        continue

print(f"\nEmbeddings generated: {len(embeddings)}")
print(f"Coverage: {len(embeddings) / len(df) * 100:.1f}% of dataset")

# Convert to arrays
embeddings_array = np.array(embeddings)
valid_df = pd.DataFrame(valid_products)

# Save results
print("\n[4/5] Saving embeddings and metadata...")
np.save(EMBEDDINGS_FILE, embeddings_array)
print(f"Saved embeddings to: {EMBEDDINGS_FILE}")

valid_df.to_csv(PRODUCTS_FILE, index=False)
print(f"Saved product metadata to: {PRODUCTS_FILE}")

# Display sample results
print("\n" + "=" * 60)
print("Sample Products:")
print("=" * 60)
if len(valid_df) > 0:
    cols_to_show = [col for col in ["title", "price", "average_rating"] if col in valid_df.columns]
    print(valid_df[cols_to_show].head(10))

print("\n" + "=" * 60)
print("Embedding Statistics:")
print("=" * 60)
print(f"Shape: {embeddings_array.shape}")
if len(embeddings) > 0:
    norms = np.linalg.norm(embeddings_array, axis=1)
    print(f"Mean norm: {norms.mean():.4f}")
    print(f"Min norm: {norms.min():.4f}")
    print(f"Max norm: {norms.max():.4f}")

print("\n[5/5] Generation complete!")
