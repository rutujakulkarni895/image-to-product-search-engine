"""
Generate CLIP embeddings - Test to verify correct dimensions
"""

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from pathlib import Path

# Load model and processor
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Test with a real image
image_path = Path("product_images") / "B07SM135LS.jpg"
if image_path.exists():
    image = Image.open(image_path).convert("RGB")
    print(f"Image: {image.size}")
    
    # Method 1: get_image_features with processor
    inputs = processor(images=image, return_tensors="pt")
    print(f"\nProcessor input keys: {inputs.keys()}")
    print(f"pixel_values shape: {inputs['pixel_values'].shape}")
    
    with torch.no_grad():
        embedding_output = model.get_image_features(**inputs)
        
    print(f"\nget_image_features type: {type(embedding_output)}")
    print(f"output attributes: {dir(embedding_output)[:5]}")
    
    if hasattr(embedding_output, 'shape'):
        print(f"output shape: {embedding_output.shape}")
    else:
        print(f"output: {embedding_output}")
        # Try to get the pooled output
        outputs = model.vision_model(**inputs, return_dict=True)
        print(f"\nVision model output keys: {outputs.keys()}")
        print(f"Vision pooler_output shape: {outputs.pooler_output.shape}")
    
else:
    print(f"Image not found: {image_path}")
