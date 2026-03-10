import pandas as pd
from pathlib import Path

# Use the valid price CSV
df = pd.read_csv("data/electronics_products_price_valid.csv")
image_folder = Path("product_images")

print(f"Products in dataset: {len(df)}")

# Get all image filenames
images = {f.stem: f for f in image_folder.glob("*.jpg")}
print(f"Total image files: {len(images)}")

# Categorize images
numeric_images = {}
asin_images = {}

for img_id, img_path in images.items():
    if img_id.startswith('B'):
        asin_images[img_id] = img_path
    else:
        try:
            num = int(img_id)
            numeric_images[num] = img_path
        except:
            pass

print(f"ASIN-named images: {len(asin_images)}")
print(f"Numeric-named images: {len(numeric_images)}")

# Check how many products have matching images
products_with_images_asin = df[df['parent_asin'].isin(asin_images.keys())]
print(f"Products matching ASIN-named images: {len(products_with_images_asin)}")

# Assume numeric images correspond to row indices or a specific subset
# Numeric images might be indexed 0-N or might be timestamps/IDs
sorted_numeric = sorted(numeric_images.keys())
print(f"\nFirst 10 numeric image IDs: {sorted_numeric[:10]}")
print(f"Last 10 numeric image IDs: {sorted_numeric[-10:]}")

# Check if they're sequential starting from 0 or 1
if sorted_numeric and sorted_numeric[0] in [0, 1]:
    print(f"First numeric ID: {sorted_numeric[0]}")
    print(f"Number of numeric images: {len(numeric_images)}")
    if len(numeric_images) == len(df):
        print("Numeric images count matches dataset size!")

# For now, let's use ASIN-matched images plus create a sequential mapping for others
print(f"\nStrategy: Use ASIN matches + hope numeric matches sequential order")

# Create output with image availability
df['has_image'] = df['parent_asin'].isin(asin_images.keys())
print(f"Products with image files: {df['has_image'].sum()}")

# Save for later use
df.to_csv("data/products_with_image_flags.csv", index=False)
print("Saved to: data/products_with_image_flags.csv")
