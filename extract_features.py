import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import ResNet50, preprocess_input
from tqdm import tqdm

# 1. Configuration
# Source of your split .npy frames
INPUT_DIR = "../data/splits" 
# Target for the extracted feature vectors
OUTPUT_DIR = "../data/features"
IMG_SIZE = 224

def build_feature_extractor():
    """Initializes a ResNet50 model without the top classification layer."""
    base_model = ResNet50(weights="imagenet", include_top=False, pooling="avg")
    return base_model

def main():
    # Build the CNN model once
    model = build_feature_extractor()
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # Process each split: train, val, test
    for split in ["train", "val", "test"]:
        split_path = os.path.join(INPUT_DIR, split)
        if not os.path.exists(split_path):
            continue
            
        print(f"--- Extracting features for: {split} ---")
        
        # Walk through each action category folder
        for category in sorted(os.listdir(split_path)):
            category_path = os.path.join(split_path, category)
            save_path = os.path.join(OUTPUT_DIR, split, category)
            os.makedirs(save_path, exist_ok=True)
            
            video_files = [f for f in os.listdir(category_path) if f.endswith('.npy')]
            
            for video_file in tqdm(video_files, desc=f"Category: {category}"):
                # 2. Load the 16 frames
                frames = np.load(os.path.join(category_path, video_file))
                
                # 3. Preprocess specifically for ResNet
                # Scales pixel values to match ImageNet distribution
                processed_frames = preprocess_input(frames.astype(np.float32))
                
                # 4. Forward pass through CNN
                # This turns (16, 224, 224, 3) into (16, 2048)
                features = model.predict(processed_frames, verbose=0)
                
                # 5. Save the 2048-D vectors
                np.save(os.path.join(save_path, video_file), features)

if __name__ == "__main__":
    main()