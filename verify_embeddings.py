import numpy as np
import pandas as pd

emb = np.load('embeddings/image_embeddings.npy')
df = pd.read_csv('data/products_with_embeddings.csv')

print(f'Embeddings shape: {emb.shape}')
print(f'Products: {len(df)}')
print(f'Coverage: {len(df)/5000*100:.1f}%')
print(f'\nFirst 5 products:')
print(df[['title', 'price', 'average_rating']].head())
