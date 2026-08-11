# 01_data_augmentation.py
import os
import random
import torch
import numpy as np
from PIL import Image, ImageOps, ImageFile
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

# --- PATH CONFIGURATION ---
BASE_PATH = "/content/drive/MyDrive/spidex-dataset"

ORIGINAL_DATASET_PATH = os.path.join(BASE_PATH, "original_dataset")
DOWNLOADED_DATASET_PATH = os.path.join(BASE_PATH, "downloaded_dataset")

AUGMENTED_ROOT_PATH = os.path.join(BASE_PATH, "augmented_dataset")
AUGMENTED_ORIGINAL_PATH = os.path.join(AUGMENTED_ROOT_PATH, "original_augmented_dataset")
AUGMENTED_DOWNLOADED_PATH = os.path.join(AUGMENTED_ROOT_PATH, "downloaded_augmented_dataset")

# Fix reproducibility seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff")
NUM_AUGMENTATIONS_PER_IMAGE = 3

# PIL-to-PIL image augmentation pipeline (matches legacy train_transform space)
pil_aug_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.3),
    transforms.RandomRotation(25),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.05
    ),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.1, 0.1),
        scale=(0.9, 1.1)
    )
])


def generate_and_save_augmented_dataset(source_path, target_path):
    if not os.path.isdir(source_path):
        print(f"Directory missing: {source_path}. Skipping...")
        return

    print(f"Starting offline augmentation generation for: {source_path}")
    total_generated = 0

    for root_dir, _, files in os.walk(source_path):
        for fname in sorted(files):
            if fname.startswith(".") or not fname.lower().endswith(VALID_EXTENSIONS):
                continue

            src_file_path = os.path.join(root_dir, fname)

            # Preserve exact relative subfolder layout (handles species & genus nesting)
            rel_dir = os.path.relpath(root_dir, source_path)
            dest_dir = os.path.join(target_path, rel_dir)
            os.makedirs(dest_dir, exist_ok=True)

            stem, _ = os.path.splitext(fname)

            try:
                img = Image.open(src_file_path)
                img = ImageOps.exif_transpose(img).convert("RGB")

                for i in range(1, NUM_AUGMENTATIONS_PER_IMAGE + 1):
                    aug_img = pil_aug_transform(img)
                    aug_file_name = f"{stem}_aug_{i}.png"
                    aug_save_path = os.path.join(dest_dir, aug_file_name)

                    aug_img.save(aug_save_path)
                    total_generated += 1

            except Exception as e:
                print(f"Error augmenting {src_file_path}: {e}")

    print(f"Completed {source_path} -> Total images saved: {total_generated}")


if __name__ == "__main__":
    os.makedirs(AUGMENTED_ORIGINAL_PATH, exist_ok=True)
    os.makedirs(AUGMENTED_DOWNLOADED_PATH, exist_ok=True)

    print("--- Starting Offline Augmentation Run ---")
    generate_and_save_augmented_dataset(ORIGINAL_DATASET_PATH, AUGMENTED_ORIGINAL_PATH)
    generate_and_save_augmented_dataset(DOWNLOADED_DATASET_PATH, AUGMENTED_DOWNLOADED_PATH)
    print("\nAll augmentations generated and stored successfully!")