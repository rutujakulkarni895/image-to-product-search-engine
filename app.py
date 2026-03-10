"""
Streamlit web interface for product image search.
Upload an image and get the top 5 most similar products with details.
"""

import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.utils import CLIPProductSearcher


# Page configuration
st.set_page_config(
    page_title="Product Image Search",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        color: #FF6B35;
        text-align: center;
        font-size: 2.5em;
        margin-bottom: 10px;
    }
    .result-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .metric {
        font-weight: bold;
        font-size: 1.1em;
    }
    .similarity-high {
        color: #00FF00;
    }
    .similarity-medium {
        color: #FFD700;
    }
    </style>
""", unsafe_allow_html=True)


# Session state for caching models
@st.cache_resource
def load_embeddings_and_products():
    """Load precomputed embeddings and product metadata."""
    embeddings = np.load("embeddings/image_embeddings.npy")
    products_df = pd.read_csv("data/products_with_embeddings.csv")
    return embeddings, products_df


@st.cache_resource
def load_clip_searcher():
    """Load CLIP model (cached to avoid reloading)."""
    return CLIPProductSearcher(model_name="openai/clip-vit-base-patch32")


def main():
    # Header
    st.markdown("<h1 class='main-header'>🔍 Product Image Search</h1>", unsafe_allow_html=True)
    st.markdown("<p align='center'>Upload a product image to find similar products in our catalog</p>", unsafe_allow_html=True)
    
    # Load model and data
    with st.spinner("Loading CLIP model and embeddings..."):
        embeddings, products_df = load_embeddings_and_products()
        searcher = load_clip_searcher()
    
    st.sidebar.header("⚙️ Configuration")
    top_k = st.sidebar.slider("Number of results to show", 1, 10, 5)
    
    st.sidebar.markdown("---")
    st.sidebar.header("📊 Dataset Info")
    st.sidebar.metric("Total Products", f"{len(products_df):,}")
    st.sidebar.metric("Embeddings", f"{len(embeddings):,}")
    
    # File uploader
    st.markdown("### 📤 Upload Product Image")
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=["jpg", "jpeg", "png", "bmp"],
        help="Upload a product image to search for similar items"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Your Image")
            image = Image.open(uploaded_file)
            st.image(image, use_column_width=True)
        
        with col2:
            st.markdown("#### Search Progress")
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Save uploaded image temporarily
                temp_image_path = "temp_search_image.jpg"
                image.save(temp_image_path)
                
                # Perform search
                status_text.text("🔄 Generating image embedding...")
                progress_bar.progress(25)
                
                status_text.text("🔄 Comparing with product catalog...")
                progress_bar.progress(50)
                
                results = searcher.search(
                    image_path=temp_image_path,
                    embeddings=embeddings,
                    products_df=products_df,
                    top_k=top_k,
                )
                
                progress_bar.progress(100)
                status_text.text("✅ Search complete!")
                
                # Clean up temp file
                Path(temp_image_path).unlink()
                
            except Exception as e:
                st.error(f"❌ Error during search: {str(e)}")
                return
        
        # Display results
        st.markdown("---")
        st.markdown("### 🏆 Top Results")
        
        for idx, result in enumerate(results, 1):
            with st.container():
                st.markdown(f"#### #{idx} - {result['title'][:60]}...")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    similarity = result['similarity']
                    if similarity > 0.8:
                        color = "similarity-high"
                    elif similarity > 0.6:
                        color = "similarity-medium"
                    else:
                        color = ""
                    st.markdown(f"<p class='metric {color}'>Similarity: {similarity:.4f}</p>", unsafe_allow_html=True)
                
                with col2:
                    price = result['price']
                    if price != "N/A":
                        st.metric("Price", f"${price:.2f}" if isinstance(price, (int, float)) else price)
                    else:
                        st.metric("Price", "N/A")
                
                with col3:
                    rating = result['rating']
                    if rating != "N/A":
                        st.metric("Rating", f"{rating}⭐", delta=f"{int(result['rating_count'])} reviews")
                    else:
                        st.metric("Rating", "N/A")
                
                st.markdown(f"**ASIN:** `{result['product_asin']}`")
                st.markdown("---")
        
        # Statistics
        st.markdown("### 📈 Search Statistics")
        stat_col1, stat_col2, stat_col3 = st.columns(3)
        
        with stat_col1:
            avg_similarity = np.mean([r['similarity'] for r in results])
            st.metric("Average Similarity", f"{avg_similarity:.4f}")
        
        with stat_col2:
            max_similarity = max([r['similarity'] for r in results])
            st.metric("Best Match", f"{max_similarity:.4f}")
        
        with stat_col3:
            valid_prices = [r['price'] for r in results if r['price'] != "N/A"]
            if valid_prices:
                avg_price = np.mean([float(p) if isinstance(p, (int, float)) else 0 for p in valid_prices])
                st.metric("Avg Price", f"${avg_price:.2f}")
    
    else:
        st.info("👆 Upload an image to get started!")
        
        # Display feature information
        st.markdown("---")
        st.markdown("### 💡 Features")
        st.markdown("""
        - 🎯 **Fast Search**: Uses CLIP embeddings for efficient similarity search
        - 💰 **Price Information**: See product prices at a glance
        - ⭐ **Ratings**: View customer ratings and review counts
        - 🔝 **Top 5 Results**: Find the most similar products instantly
        - 🚀 **Scalable**: Optimized for large product catalogs
        """)
        
        st.markdown("### 🔧 Technical Details")
        st.markdown(f"""
        - **Model**: OpenAI CLIP (ViT-B/32)
        - **Total Products**: {len(products_df):,}
        - **Embeddings**: {len(embeddings):,}
        - **Embedding Dimension**: {embeddings.shape[1]}
        """)


if __name__ == "__main__":
    main()
