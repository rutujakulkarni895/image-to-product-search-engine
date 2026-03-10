from datasets import load_dataset

dataset = load_dataset(
    "McAuley-Lab/Amazon-Reviews-2023",
    "0core_rating_only_Electronics",
    trust_remote_code=True,
    download_mode="reuse_dataset_if_exists"
)

print(dataset)