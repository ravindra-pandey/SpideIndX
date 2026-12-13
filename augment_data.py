# 01_data_augmentation_fast.py
import hashlib
import os
import random
import sys
import torch
import cv2
import numpy as np
from pathlib import Path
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
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
NUM_AUGMENTATIONS_PER_IMAGE = 3
# Training resizes to at most 518px. Capping the long side keeps a large
# TIFF from holding gigabytes while the saved crop still has extra detail.
MAX_SIDE = 2048
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

gpu_aug_transform = v2.Compose([
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomVerticalFlip(p=0.3),
    v2.RandomRotation(degrees=25),
    v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
    v2.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
])


def log(message):
    print(message, flush=True)


def seed_for_path(path):
    digest = int(hashlib.sha256(path.encode("utf-8")).hexdigest()[:8], 16)
    value = (SEED + digest) % (2 ** 31)
    random.seed(value)
    np.random.seed(value % (2 ** 32 - 1))
    torch.manual_seed(value)
    if DEVICE == "cuda":
        torch.cuda.manual_seed(value)


def output_paths(dest_dir, stem):
    return [
        os.path.join(dest_dir, f"{stem}_aug_{i}.png")
        for i in range(1, NUM_AUGMENTATIONS_PER_IMAGE + 1)
    ]


def already_saved(paths):
    return all(os.path.isfile(path) and os.path.getsize(path) > 0 for path in paths)


def load_rgb(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    height, width = bgr.shape[:2]
    long_side = max(height, width)
    if long_side > MAX_SIDE:
        scale = MAX_SIDE / long_side
        bgr = cv2.resize(
            bgr,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def to_uint8(image):
    image = image.detach().cpu()
    if image.dtype.is_floating_point:
        peak = float(image.max()) if image.numel() else 1.0
        if peak <= 1.0:
            image = image.clamp(0, 1).mul(255)
        else:
            image = image.clamp(0, 255)
        image = image.to(torch.uint8)
    elif image.dtype != torch.uint8:
        image = image.to(torch.uint8)
    return image.contiguous()


def generate_and_save_augmented_dataset(source_path, target_path):
    if not os.path.isdir(source_path):
        log(f"Error: Directory missing: {source_path}")
        return

    log(f"Starting augmentation on [{DEVICE}]...")
    os.makedirs(target_path, exist_ok=True)

    all_files = []
    for root_dir, _, files in os.walk(source_path):
        for fname in sorted(files):
            ext = os.path.splitext(fname)[1].lower()
            if fname.startswith(".") or ext not in VALID_EXTENSIONS:
                continue
            src_path = os.path.join(root_dir, fname)
            rel_dir = os.path.relpath(root_dir, source_path)
            dest_dir = os.path.join(target_path, rel_dir)
            os.makedirs(dest_dir, exist_ok=True)
            stem = os.path.splitext(fname)[0]
            all_files.append((src_path, dest_dir, stem))

    total_images = len(all_files)
    log(f"Discovered {total_images} source images.")
    log(f"Each image gets {NUM_AUGMENTATIONS_PER_IMAGE} augmented files. Existing files are skipped.")

    saved = 0
    skipped = 0
    failed = 0
    for idx, (src_file_path, dest_dir, stem) in enumerate(all_files, start=1):
        paths = output_paths(dest_dir, stem)
        if already_saved(paths):
            skipped += 1
            if idx % 100 == 0 or idx == total_images:
                log(f"Progress: [{idx}/{total_images}] saved {saved}, skipped {skipped}, failed {failed}")
            continue

        try:
            rgb = load_rgb(src_file_path)
            if rgb is None:
                failed += 1
                log(f"Could not read {src_file_path}")
                continue

            seed_for_path(src_file_path)
            img_t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).to(DEVICE)
            with torch.no_grad():
                for aug_index, save_path in enumerate(paths, start=1):
                    augmented = gpu_aug_transform(img_t)
                    write_png(to_uint8(augmented), save_path, compression_level=1)
                    del augmented
            del img_t
            saved += 1
        except Exception as exc:
            failed += 1
            log(f"Error processing {src_file_path}: {exc}")
            for save_path in paths:
                if os.path.isfile(save_path):
                    os.remove(save_path)

        if DEVICE == "cuda" and idx % 25 == 0:
            torch.cuda.empty_cache()

        if idx % 100 == 0 or idx == total_images:
            log(f"Progress: [{idx}/{total_images}] saved {saved}, skipped {skipped}, failed {failed}")

    log(f"Completed. Saved {saved}, skipped {skipped}, failed {failed}.")
    log(f"Augmented images: {target_path}")


if __name__ == "__main__":
    try:
        generate_and_save_augmented_dataset(ORIGINAL_DATASET_PATH, AUGMENTED_ORIGINAL_PATH)
    except KeyboardInterrupt:
        log("Stopped. Run the same command again to continue from the files already written.")
        sys.exit(1)
