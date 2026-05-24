import os
import shutil
import random
from sklearn.model_selection import train_test_split

# 1. Configuration
# Source of your extracted .npy frames
SOURCE_DIR = "../data/frames" 
# Target for the splits
SPLIT_DIR = "../data/splits"

# 2. Define Split Ratios (80% Train, 10% Val, 10% Test)
TRAIN_SIZE = 0.8
VAL_SIZE = 0.1
TEST_SIZE = 0.1

def create_splits():
    """Distributes video frame files into Train, Val, and Test folders."""
    categories = sorted(os.listdir(SOURCE_DIR))
    
    for category in categories:
        print(f"Splitting category: {category}")
        category_path = os.path.join(SOURCE_DIR, category)
        
        if not os.path.isdir(category_path):
            continue
            
        # Get all .npy files for this specific action
        files = [f for f in os.listdir(category_path) if f.endswith('.npy')]
        
        # First split: Separate Training set
        train_files, temp_files = train_test_split(
            files, train_size=TRAIN_SIZE, random_state=42, shuffle=True
        )
        
        # Second split: Separate Validation and Testing from the remaining 20%
        # (0.5 of 20% = 10% each)
        val_files, test_files = train_test_split(
            temp_files, train_size=0.5, random_state=42, shuffle=True
        )
        
        # 3. Save to folders
        file_mapping = {
            "train": train_files,
            "val": val_files,
            "test": test_files
        }
        
        for split_name, file_list in file_mapping.items():
            split_path = os.path.join(SPLIT_DIR, split_name, category)
            os.makedirs(split_path, exist_ok=True)
            
            for f in file_list:
                src_file = os.path.join(category_path, f)
                dst_file = os.path.join(split_path, f)
                # Copying instead of moving keeps your original 'frames' folder intact
                shutil.copy(src_file, dst_file)

if __name__ == "__main__":
    create_splits()
    print("✅ Dataset successfully split into Train, Val, and Test sets.")