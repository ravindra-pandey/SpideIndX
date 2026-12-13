# 01_data_augmentation_fast.py
import os
import random
import torch
import cv2
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from torchvision.transforms import v2
from torchvision.io import write_png

# Dataset sits next to the repo: ~/Spidex/spidex-dataset
_REPO_ROOT = Path(__file__).resolve().parent
_WORKSPACE = _REPO_ROOT.parent
BASE_PATH = os.environ.get("SPIDEX_DATA", str(_WORKSPACE / "spidex-dataset"))
ORIGINAL_DATASET_PATH = os.path.join(BASE_PATH, "original_dataset")
AUGMENTED_ROOT_PATH = os.path.join(BASE_PATH, "augmented_dataset")
AUGMENTED_ORIGINAL_PATH = os.path.join(AUGMENTED_ROOT_PATH, "original_augmented_dataset")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
NUM_AUGMENTATIONS_PER_IMAGE = 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# GPU hardware transform pipeline (matches your legacy transform parameter space)
gpu_aug_transform = v2.Compose([
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomVerticalFlip(p=0.3),
    v2.RandomRotation(degrees=25),
    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    v2.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
])

def save_image_worker(tensor_cpu: torch.Tensor, save_path: str):
    """C++ libpng writer; level 1 compression writes ~5-8x faster than PIL."""
    write_png(tensor_cpu, save_path, compression_level=1)

def generate_and_save_augmented_dataset(source_path, target_path):
    if not os.path.isdir(source_path):
        print(f"Error: Directory missing: {source_path}")
        return

    print(f"Starting GPU memory augmentation on [{DEVICE}]...")
    os.makedirs(target_path, exist_ok=True)

    # 1. Index all valid source images
    all_files = []
    for root_dir, _, files in os.walk(source_path):
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if not fname.startswith(".") and ext in VALID_EXTENSIONS:
                src_path = os.path.join(root_dir, fname)
                rel_dir = os.path.relpath(root_dir, source_path)
                dest_dir = os.path.join(target_path, rel_dir)
                os.makedirs(dest_dir, exist_ok=True)
                stem = os.path.splitext(fname)[0]
                all_files.append((src_path, dest_dir, stem))

    total_images = len(all_files)
    print(f"Discovered {total_images} source images.")
    print(f"Generating {total_images * NUM_AUGMENTATIONS_PER_IMAGE} augmented samples directly in local NVMe disk...")

    # 2. Process with multi-threaded async disk write pool
    with ThreadPoolExecutor(max_workers=8) as executor:
        for idx, (src_file_path, dest_dir, stem) in enumerate(all_files, start=1):
            try:
                # Fast BGR load -> RGB uint8
                bgr = cv2.imread(src_file_path, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                # Move single image tensor (C, H, W) to GPU
                img_t = torch.from_numpy(rgb).permute(2, 0, 1).to(DEVICE)

                # Stack N identical copies into batch [3, C, H, W] for single GPU pass
                stacked = img_t.unsqueeze(0).repeat(NUM_AUGMENTATIONS_PER_IMAGE, 1, 1, 1)

                with torch.no_grad():
                    # All N augmentations computed simultaneously in GPU VRAM
                    augmented_batch = gpu_aug_transform(stacked).cpu()

                # Dispatch saving tasks to background worker threads
                for i in range(NUM_AUGMENTATIONS_PER_IMAGE):
                    aug_save_path = os.path.join(dest_dir, f"{stem}_aug_{i+1}.png")
                    executor.submit(save_image_worker, augmented_batch[i], aug_save_path)

            except Exception as e:
                print(f"Error processing {src_file_path}: {e}")

            if idx % 100 == 0 or idx == total_images:
                print(f"Progress: [{idx}/{total_images}] source images processed...")

    print(f"\nCompleted! All augmented images stored locally at: {target_path}")

if __name__ == "__main__":
    generate_and_save_augmented_dataset(ORIGINAL_DATASET_PATH, AUGMENTED_ORIGINAL_PATH)