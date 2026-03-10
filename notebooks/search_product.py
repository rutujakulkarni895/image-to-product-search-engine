"""
Search for similar products using a query image.
Returns top 5 results with similarity scores, prices, and ratings.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from src.utils import CLIPProductSearcher

# Configuration
EMBEDDINGS_FILE = "embeddings/image_embeddings.npy"
PRODUCTS_FILE = "data/products_with_embeddings.csv"

print("=" * 70)
print("Product Image Search - Top 5 Results")
print("=" * 70)

# Load precomputed embeddings and product data
print("\n[1/3] Loading embeddings and product data...")
embeddings = np.load(EMBEDDINGS_FILE)
products_df = pd.read_csv(PRODUCTS_FILE)
print(f"Loaded {len(embeddings)} embeddings")

# Initialize searcher
print("\n[2/3] Loading CLIP model...")
searcher = CLIPProductSearcher()

# Search for similar products
test_image = "test.jpg"
print(f"\n[3/3] Searching for products similar to: {test_image}")

if not Path(test_image).exists():
    print(f"\n⚠ Warning: {test_image} not found!")
    print("Please provide a valid image path.")
else:
    results = searcher.search(
        image_path=test_image,
        embeddings=embeddings,
        products_df=products_df,
        top_k=5,
    )
    
    print("\n" + "=" * 70)
    print("TOP 5 SIMILAR PRODUCTS")
    print("=" * 70)
    
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['title']}")
        print(f"   Similarity Score: {result['similarity']:.4f}")
        print(f"   Price: ${result['price']}" if result['price'] != "N/A" else "   Price: N/A")
        print(f"   Rating: {result['rating']} ⭐ ({result['rating_count']} reviews)" 
              if result['rating'] != "N/A" else "   Rating: N/A")
        print(f"   ASIN: {result['product_asin']}")