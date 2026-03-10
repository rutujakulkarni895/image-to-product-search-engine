"""
Utility functions for CLIP-based product image search.
Handles embedding generation and similarity search operations.
"""

import numpy as np
import pandas as pd
import torch
from PIL import Image
from pathlib import Path
from typing import List, Tuple
from sklearn.metrics.pairwise import cosine_similarity
from transformers import CLIPProcessor, CLIPModel
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CLIPProductSearcher:
    """
    CLIP-based product image searcher.
    Generates embeddings for product images and performs cosine similarity search.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = None):
        """
        Initialize the CLIP model and processor.
        
        Args:
            model_name: HuggingFace model identifier
            device: 'cuda' or 'cpu'. Auto-detects if None.
        """
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Loading CLIP model: {model_name}")
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"Using device: {self.device}")

    def generate_embeddings(
        self,
        df: pd.DataFrame,
        image_folder: str,
        image_col: str = "parent_asin",
        image_ext: str = ".jpg",
        batch_size: int = 32,
    ) -> Tuple[np.ndarray, pd.DataFrame]:
        """
        Generate CLIP embeddings for all products with available images.
        Uses direct ASIN matching (most products) and falls back to numeric naming.
        
        Args:
            df: DataFrame with product information
            image_folder: Path to folder containing product images
            image_col: Column name containing image identifiers
            image_ext: Image file extension (e.g., '.jpg')
            batch_size: Batch size for processing (speeds up generation)
            
        Returns:
            embeddings: NumPy array of shape (n_products, 512)
            valid_products: DataFrame with only valid products that have embeddings
        """
        embeddings = []
        valid_indices = []
        
        total = len(df)
        logger.info(f"Processing {total} products...")
        
        # First, check which files exist
        image_folder_path = Path(image_folder)
        existing_images = set()
        for f in image_folder_path.glob("*" + image_ext):
            existing_images.add(f.stem)
        logger.info(f"Found {len(existing_images)} image files")
        
        for idx, (_, row) in enumerate(df.iterrows()):
            if (idx + 1) % 100 == 0:
                logger.info(f"Processed {idx + 1}/{total} products. Valid: {len(embeddings)}")
            
            image_name = str(row[image_col])
            
            # Check if image exists
            if image_name not in existing_images:
                continue
            
            image_path = image_folder_path / f"{image_name}{image_ext}"
            
            try:
                # Load and process image
                image = Image.open(image_path).convert("RGB")
                
                # Generate embedding
                with torch.no_grad():
                    inputs = self.processor(images=image, return_tensors="pt")
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                    image_features = self.model.get_image_features(**inputs)
                
                # Normalize embedding - flatten because get_image_features returns shape (1, 512)
                embedding = image_features.cpu().numpy().flatten()
                embedding = embedding / np.linalg.norm(embedding)
                
                embeddings.append(embedding)
                valid_indices.append(idx)
                
            except Exception as e:
                logger.debug(f"Error processing {image_path}: {e}")
                continue
        
        logger.info(f"Generated {len(embeddings)} embeddings")
        
        # Create array and filter DataFrame
        embeddings_array = np.array(embeddings)
        valid_df = df.iloc[valid_indices].reset_index(drop=True)
        
        return embeddings_array, valid_df

    def search(
        self,
        image_path: str,
        embeddings: np.ndarray,
        products_df: pd.DataFrame,
        top_k: int = 5,
    ) -> List[Tuple[str, float, dict]]:
        """
        Search for similar products given a query image.
        
        Args:
            image_path: Path to query image
            embeddings: Array of precomputed product embeddings
            products_df: DataFrame with product metadata
            top_k: Number of results to return
            
        Returns:
            List of tuples: (product_title, similarity_score, product_row_dict)
        """
        # Generate query embedding
        logger.info("Generating query embedding...")
        image = Image.open(image_path).convert("RGB")
        
        with torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            vision_outputs = self.model.vision_model(**inputs, return_dict=True)
            query_embedding = vision_outputs.pooler_output[0].cpu().numpy()
        
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        
        # Compute similarities
        logger.info("Computing similarities...")
        similarities = cosine_similarity(query_embedding.reshape(1, -1), embeddings)[0]
        
        # Get top-k results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            product = products_df.iloc[idx]
            results.append({
                "title": product.get("title", "N/A"),
                "price": product.get("price", "N/A"),
                "similarity": float(similarities[idx]),
                "product_asin": product.get("parent_asin", "N/A"),
                "rating": product.get("average_rating", "N/A"),
                "rating_count": product.get("rating_number", "N/A"),
            })
        
        return results

    def search_text_to_image(
        self,
        query_text: str,
        embeddings: np.ndarray,
        products_df: pd.DataFrame,
        top_k: int = 5,
    ) -> List[dict]:
        """
        Bonus: Search products using text queries.
        
        Args:
            query_text: Text description of desired product
            embeddings: Array of precomputed product embeddings
            products_df: DataFrame with product metadata
            top_k: Number of results to return
            
        Returns:
            List of matching products with similarity scores
        """
        with torch.no_grad():
            inputs = self.processor(text=query_text, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            text_outputs = self.model.text_model(**inputs, return_dict=True)
            text_embedding = text_outputs.pooler_output[0].cpu().numpy()
        
        text_embedding = text_embedding / np.linalg.norm(text_embedding)
        
        similarities = cosine_similarity(text_embedding.reshape(1, -1), embeddings)[0]
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            product = products_df.iloc[idx]
            results.append({
                "title": product.get("title", "N/A"),
                "price": product.get("price", "N/A"),
                "similarity": float(similarities[idx]),
                "product_asin": product.get("parent_asin", "N/A"),
            })
        
        return results
