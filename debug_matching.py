import pandas as pd
from pathlib import Path

# Check exact matching
df = pd.read_csv("data/electronics_products_price_valid.csv")

# Get existing images
image_folder = Path("product_images")
existing_images = {f.stem for f in image_folder.glob("*jpg")}

print(f"Dataset rows: {len(df)}")
print(f"Existing images: {len(existing_images)}")

# Check direct matches
matches = 0
non_matches = []

for idx, row in df.iterrows():
    asin = row['parent_asin']
    if asin in existing_images:
        matches += 1
    else:
        if len(non_matches) < 10:
            non_matches.append(asin)

print(f"\nDirect ASIN matches: {matches}")
print(f"First 10 non-matching ASINs: {non_matches}")

# Sample some actual image names
sample_images = list(existing_images)[:10]
print(f"\nSample image names: {sample_images}")

# Look for the first ASIN in image files  
first_asin = df.iloc[0]['parent_asin']
print(f"\nFirst ASIN in dataset: {first_asin}")
print(f"Does image file exist for it? {first_asin in existing_images}")

# Check for whitespace issues
print("\nChecking for whitespace issues...")
first_csv_asin = df.iloc[0]['parent_asin']
print(f"CSV ASIN: '{first_csv_asin}' (len={len(first_csv_asin)})")

# Check if image exists with potential whitespace
for img in existing_images:
    if img.strip() == first_csv_asin or img == first_csv_asin:
        print(f"Found match in images: {img}")
        break
