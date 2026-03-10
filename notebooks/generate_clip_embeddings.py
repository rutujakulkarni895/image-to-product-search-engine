"""
Generate CLIP embeddings for all products in the dataset.
Fixes the previous issues: saves to correct location and processes all available images.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from src.utils import CLIPProductSearcher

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
print("\n[1/4] Loading dataset...")
df = pd.read_csv(f"{DATA_FOLDER}/electronics_products_price_valid.csv")
print(f"Total products in dataset: {len(df)}")

# Initialize CLIP searcher
print("\n[2/4] Loading CLIP model...")
searcher = CLIPProductSearcher(model_name="openai/clip-vit-base-patch32")

# Generate embeddings
print("\n[3/4] Generating embeddings for products with images...")
embeddings, valid_products = searcher.generate_embeddings(
    df=df,
    image_folder=IMAGE_FOLDER,
    image_col="parent_asin",
    image_ext=".jpg",
    batch_size=32,
)

print(f"\nEmbeddings generated: {len(embeddings)}")
print(f"Coverage: {len(embeddings) / len(df) * 100:.1f}% of dataset")

# Save results
print("\n[4/4] Saving embeddings and metadata...")
np.save(EMBEDDINGS_FILE, embeddings)
print(f"Saved embeddings to: {EMBEDDINGS_FILE}")

valid_products.to_csv(PRODUCTS_FILE, index=False)
print(f"Saved product metadata to: {PRODUCTS_FILE}")

# Display sample results
print("\n" + "=" * 60)
print("Sample Products:")
print("=" * 60)
print(valid_products[["title", "price", "average_rating"]].head(10))

print("\n" + "=" * 60)
print("Embedding Statistics:")
print("=" * 60)
print(f"Shape: {embeddings.shape}")
print(f"Mean norm: {np.linalg.norm(embeddings, axis=1).mean():.4f}")
print(f"Min norm: {np.linalg.norm(embeddings, axis=1).min():.4f}")
print(f"Max norm: {np.linalg.norm(embeddings, axis=1).max():.4f}")

print("\nGeneration complete!")