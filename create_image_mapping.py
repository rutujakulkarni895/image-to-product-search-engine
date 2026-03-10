import pandas as pd
from pathlib import Path

# Use the valid price CSV which has 4282 rows (matching our 4281 images)
df = pd.read_csv("data/electronics_products_price_valid.csv")
print(f"Products in electronics_products_price_valid.csv: {len(df)}")

# Get list of image files, sorted numerically
image_folder = Path("product_images")
images = sorted([int(f.stem) for f in image_folder.glob("*.jpg")])
print(f"Total image files: {len(images)}")
print(f"First 10 image IDs: {images[:10]}")
print(f"Last 10 image IDs: {images[-10:]}")

# Check if images are sequential
if len(images) > 1:
    is_sequential = all(images[i+1] - images[i] == 1 for i in range(len(images)-1))
    print(f"Images are sequential: {is_sequential}")
    
# Let's assume images are indexed by row in the CSV
# Create a new mapping
print(f"\nCreating mapping...")
df_with_index = df.copy()
df_with_index['image_id'] = range(len(df))

# Create a mapping from image number to ASIN for filtering
print(f"\nVerifying product columns:")
print(df.columns.tolist())

# Save the mapping for embedding generation
df_with_index.to_csv("data/products_with_image_ids.csv", index=False)
print("\nSaved mapping to: data/products_with_image_ids.csv")

print(f"\nFirst 5 rows:")
print(df_with_index[['parent_asin', 'title', 'price', 'image_id']].head())
