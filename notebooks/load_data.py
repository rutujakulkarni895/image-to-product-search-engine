from datasets import load_dataset
import pandas as pd

dataset = load_dataset(
    "McAuley-Lab/Amazon-Reviews-2023",
    "raw_meta_Electronics",
    split="full",
    trust_remote_code=True
)

df = dataset.to_pandas()

# Sample 5000 products only
df = df.sample(n=5000, random_state=42)

df.to_csv("data/products.csv", index=False)

print("Dataset saved.")