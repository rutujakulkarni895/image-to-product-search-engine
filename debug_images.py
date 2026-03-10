import pandas as pd
from pathlib import Path

df = pd.read_csv("data/products.csv")

# Check first 20 parent_asin values
print("First 20 parent_asin values:")
print(df['parent_asin'].head(20).values)
print()

# Check if images exist for these products
image_folder = Path("product_images")
found_images = 0
missing_images = 0

for asin in df['parent_asin'].head(100):
    image_path = image_folder / f"{asin}.jpg"
    if image_path.exists():
        found_images += 1
    else:
        missing_images += 1
        if missing_images <= 5:
            print(f"Missing: {image_path}")

print(f"\nIn first 100 products:")
print(f"  Found images: {found_images}")
print(f"  Missing images: {missing_images}")

# Sample existing images to format
existing = list(image_folder.glob("*.jpg"))
if existing:
    print(f"\nSample image names from disk:")
    for img in existing[:5]:
        print(f"  {img.name}")
