import os
import shutil
from sklearn.model_selection import train_test_split
import random

def prepare_dataset(source_dir, target_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """Prepare dataset by splitting into train/val/test"""
    
    # Create directories
    for split in ['train', 'validation', 'test']:
        os.makedirs(os.path.join(target_dir, split), exist_ok=True)
    
    # For each class
    for class_name in os.listdir(source_dir):
        class_path = os.path.join(source_dir, class_name)
        if not os.path.isdir(class_path):
            continue
        
        # Get all images
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Split
        train_imgs, temp_imgs = train_test_split(
            images, train_size=train_ratio, random_state=42
        )
        val_imgs, test_imgs = train_test_split(
            temp_imgs, train_size=val_ratio/(val_ratio+test_ratio), random_state=42
        )
        
        # Copy files
        for split, img_list in [('train', train_imgs), ('validation', val_imgs), ('test', test_imgs)]:
            split_dir = os.path.join(target_dir, split, class_name)
            os.makedirs(split_dir, exist_ok=True)
            
            for img in img_list:
                src = os.path.join(class_path, img)
                dst = os.path.join(split_dir, img)
                shutil.copy2(src, dst)
        
        print(f"{class_name}: Train={len(train_imgs)}, Val={len(val_imgs)}, Test={len(test_imgs)}")

if __name__ == "__main__":
    # Usage example
    prepare_dataset('raw_data', 'data')
    print("Dataset prepared successfully!")