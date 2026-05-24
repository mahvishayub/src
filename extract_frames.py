import cv2
import os
import numpy as np
from tqdm import tqdm

# 1. Configuration Constants
IMG_SIZE = 224
NUM_FRAMES = 16
# Path to your raw UCF50 videos folder
DATA_DIR = "../data/UCF50" 
# Where to save the processed frames
OUTPUT_DIR = "../data/frames" 

def extract_video_frames(video_path):
    """Extracts exactly 16 frames from a single video file."""
    cap = cv2.VideoCapture(video_path)
    frames = []
    
    # Get total frame count to calculate step size
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < NUM_FRAMES:
        cap.release()
        return None
        
    # Pick 16 indices evenly spaced throughout the video
    idxs = np.linspace(0, total_frames - 1, NUM_FRAMES, dtype=int)
    
    current_frame = 0
    while len(frames) < NUM_FRAMES:
        ret, frame = cap.read()
        if not ret:
            break
        
        if current_frame in idxs:
            # Standardize frame size and color space
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
            
        current_frame += 1
        
    cap.release()
    return np.array(frames)

def main():
    """Main loop to process all categories and videos."""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    # Categories are the subfolders in UCF50
    categories = sorted(os.listdir(DATA_DIR))
    
    for category in categories:
        category_path = os.path.join(DATA_DIR, category)
        if not os.path.isdir(category_path):
            continue
            
        save_path = os.path.join(OUTPUT_DIR, category)
        os.makedirs(save_path, exist_ok=True)
        
        print(f"Processing Category: {category}")
        videos = [v for v in os.listdir(category_path) if v.endswith(('.avi', '.mp4'))]
        
        for video_name in tqdm(videos):
            video_input_path = os.path.join(category_path, video_name)
            video_output_path = os.path.join(save_path, video_name.split('.')[0] + ".npy")
            
            # Skip if already processed
            if os.path.exists(video_output_path):
                continue
                
            frames = extract_video_frames(video_input_path)
            
            if frames is not None:
                # Save as numpy array for fast loading later
                np.save(video_output_path, frames)

if __name__ == "__main__":
    main()