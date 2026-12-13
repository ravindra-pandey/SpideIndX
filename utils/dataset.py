# utils/dataset.py
import csv
import os
import re
import random
from collections import Counter
import torch
from PIL import Image, ImageOps, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

from config.settings import REPORTS_ROOT

ImageFile.LOAD_TRUNCATED_IMAGES = True
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff")


class ResizeWithPadding:
    def __init__(self, size=518, fill=(255, 255, 255)):
        self.size = size
        self.fill = fill

    def __call__(self, image):
        image = image.copy()
        image.thumbnail((self.size, self.size), Image.Resampling.LANCZOS)
        new_image = Image.new("RGB", (self.size, self.size), self.fill)
        left = (self.size - image.width) // 2
        top = (self.size - image.height) // 2
        new_image.paste(image, (left, top))
        return new_image


def get_eval_transform(size=518):
    return transforms.Compose([
        ResizeWithPadding(size=size, fill=(255, 255, 255)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


class DorsalSpiderDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["path"])
        image = ImageOps.exif_transpose(image).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, sample["label"]

    def __len__(self):
        return len(self.samples)


def list_species_from_folder(folder):
    if not os.path.isdir(folder):
        return []
    return [
        d.strip() for d in os.listdir(folder)
        if not d.startswith(".") and os.path.isdir(os.path.join(folder, d))
    ]


def normalize_stem(text):
    stem = os.path.splitext(os.path.basename(text))[0].lower()
    stem = re.sub(r"(_aug|_augmented)[_-]?\d+$", "", stem)
    stem = re.sub(r"_original$", "", stem)
    stem = re.sub(r"[^a-z0-9]+", "_", stem)
    return stem.strip("_")


def real_split_counts(n, train_ratio=0.80, val_ratio=0.10, test_ratio=0.10, min_val=2, min_test=2):
    """Return (train, val, test) counts for one species.

    Uses 80/10/10 when each 10% slice is already at least 2 photos.
    Smaller species still keep 2 validation and 2 test photos, and the
    remainder stays in train. Any leftover from flooring goes to train.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio, val_ratio, and test_ratio must sum to 1.")
    minimum = min_val + min_test + 1
    if n < minimum:
        raise ValueError(
            f"Need at least {minimum} real photos for {min_val} validation, "
            f"{min_test} test, and 1 train image; found {n}."
        )
    n_val = max(min_val, int(n * val_ratio))
    n_test = max(min_test, int(n * test_ratio))
    while n_val + n_test >= n:
        if n_test > min_test and n_test >= n_val:
            n_test -= 1
        elif n_val > min_val:
            n_val -= 1
        else:
            break
    return n - n_val - n_test, n_val, n_test


def class_split_rows(train_samples, val_real, test_real, species_names):
    """One row per species: real train/val/test and the training total with augmentations."""
    def counts(rows):
        return Counter(sample["species"] for sample in rows)

    real_train = counts(sample for sample in train_samples if "augmented" not in sample.get("source", ""))
    augmented = counts(sample for sample in train_samples if "augmented" in sample.get("source", ""))
    val_counts = counts(val_real)
    test_counts = counts(test_real)
    rows = []
    for species in species_names:
        n_train = real_train[species]
        n_val = val_counts[species]
        n_test = test_counts[species]
        n_aug = augmented[species]
        rows.append({
            "species": species,
            "real_train": n_train,
            "real_val": n_val,
            "real_test": n_test,
            "real_total": n_train + n_val + n_test,
            "augmented_train": n_aug,
            "train_total": n_train + n_aug,
        })
    return rows


def write_class_split_counts(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = [
        "species", "real_train", "real_val", "real_test",
        "real_total", "augmented_train", "train_total",
    ]
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_dataset_splits(
    base_path,
    train_ratio=0.80,
    val_ratio=0.10,
    test_ratio=0.10,
    min_val_images=2,
    min_test_images=2,
):
    orig_path = os.path.join(base_path, "original_dataset")
    down_path = os.path.join(base_path, "downloaded_dataset")
    aug_orig_path = os.path.join(base_path, "augmented_dataset", "original_augmented_dataset")
    aug_down_path = os.path.join(base_path, "augmented_dataset", "downloaded_augmented_dataset")

    species_names = sorted(list(set(list_species_from_folder(orig_path) + list_species_from_folder(down_path))))
    class_to_idx = {species: idx for idx, species in enumerate(species_names)}

    def collect_samples(dataset_path, source_name):
        samples = []
        for species in species_names:
            species_dir = None
            if os.path.isdir(dataset_path):
                for folder in os.listdir(dataset_path):
                    if folder.strip() == species:
                        species_dir = os.path.join(dataset_path, folder)
                        break
            if species_dir is None:
                continue

            label = class_to_idx[species]
            for root_dir, _, files in os.walk(species_dir):
                for fname in sorted(files):
                    if not fname.startswith(".") and fname.lower().endswith(VALID_EXTENSIONS):
                        samples.append({
                            "path": os.path.join(root_dir, fname),
                            "label": label,
                            "species": species,
                            "stem": os.path.splitext(fname)[0],
                            "source": source_name
                        })
        return samples

    real_samples = collect_samples(orig_path, "original") + collect_samples(down_path, "downloaded")

    class_to_samples = {}
    for sample in real_samples:
        class_to_samples.setdefault(sample["label"], []).append(sample)

    train_real, val_real, test_real = [], [], []
    too_small = []
    needed = min_val_images + min_test_images + 1
    for species in species_names:
        samples = class_to_samples.get(class_to_idx[species], [])
        n = len(samples)
        if n < needed:
            too_small.append((species, n))
            continue
        random.shuffle(samples)
        n_train, n_val, n_test = real_split_counts(
            n,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            min_val=min_val_images,
            min_test=min_test_images,
        )
        train_real.extend(samples[:n_train])
        val_real.extend(samples[n_train:n_train + n_val])
        test_real.extend(samples[n_train + n_val:n_train + n_val + n_test])
    if too_small:
        detail = ", ".join(f"{name} ({n})" for name, n in too_small)
        raise ValueError(
            f"These species have fewer than {needed} real photos, so they cannot "
            f"keep {min_val_images} validation and {min_test_images} test images: {detail}"
        )

    # Augmentations follow the real training photo only. Validation and test stay real.
    def stems_by_source(rows):
        grouped = {}
        for sample in rows:
            key = (sample["source"], sample["species"])
            grouped.setdefault(key, set()).add(normalize_stem(sample["stem"]))
        return grouped

    train_keys = stems_by_source(train_real)
    held_out_keys = stems_by_source(val_real + test_real)

    augmented_train = []
    for source_name, aug_root in [("original", aug_orig_path), ("downloaded", aug_down_path)]:
        if not os.path.isdir(aug_root):
            continue
        for species in species_names:
            species_dir = None
            for folder in os.listdir(aug_root):
                if folder.strip() == species:
                    species_dir = os.path.join(aug_root, folder)
                    break
            if species_dir is None:
                continue

            label = class_to_idx[species]
            allowed_stems = train_keys.get((source_name, species), set()) - held_out_keys.get((source_name, species), set())

            for root_dir, _, files in os.walk(species_dir):
                for fname in sorted(files):
                    if fname.startswith(".") or not fname.lower().endswith(VALID_EXTENSIONS):
                        continue
                    aug_stem = normalize_stem(fname)
                    if aug_stem in allowed_stems:
                        augmented_train.append({
                            "path": os.path.join(root_dir, fname),
                            "label": label,
                            "species": species,
                            "stem": os.path.splitext(fname)[0],
                            "source": source_name + "_augmented"
                        })

    train_samples = train_real + augmented_train
    random.shuffle(train_samples)
    split_rows = class_split_rows(train_samples, val_real, test_real, species_names)
    write_class_split_counts(split_rows, os.path.join(REPORTS_ROOT, "class_split_counts.csv"))
    print(
        f"Real photos: train {len(train_real)}, val {len(val_real)}, test {len(test_real)}. "
        f"Training rows with augmentations: {len(train_samples)}."
    )
    print("Per class: real train / real total / train total (real + augmented)")
    for row in split_rows:
        print(
            f"  {row['species']}: {row['real_train']} / {row['real_total']} / {row['train_total']}"
        )
    return train_samples, val_real, test_real, train_real, species_names, class_to_idx