import pandas as pd
import requests
from pathlib import Path
from tqdm import tqdm

# ============================
# CONFIG
# ============================

DATASET_PATH = "electronics_products_price_valid.csv"
OUTPUT_DIR = "product_images"
MAX_IMAGES = 4282   # change if you want fewer

# ============================
# LOAD DATASET
# ============================

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH)

print("Total products:", len(df))

# ============================
# CREATE IMAGE FOLDER
# ============================

Path(OUTPUT_DIR).mkdir(exist_ok=True)

# ============================
# DOWNLOAD IMAGES
# ============================

success = 0
failed = 0

for i, row in tqdm(df.head(MAX_IMAGES).iterrows(), total=MAX_IMAGES):

    url = row["image_url"]
    asin = row["parent_asin"]

    try:
        response = requests.get(url, timeout=10)

        if response.status_code == 200:

            filepath = f"{OUTPUT_DIR}/{asin}.jpg"

            with open(filepath, "wb") as f:
                f.write(response.content)

            success += 1
        else:
            failed += 1

    except Exception:
        failed += 1

print("\nDownload completed")
print("Successful:", success)
print("Failed:", failed)
print("Images saved in:", OUTPUT_DIR)