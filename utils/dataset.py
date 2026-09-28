# utils/dataset.py
import os
import re
import random
import torch
from PIL import Image, ImageOps, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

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


def load_dataset_splits(base_path, train_ratio=0.80, min_images_for_test=2):
    orig_path = os.path.join(base_path, "original_dataset")
    down_path = os.path.join(base_path, "downloaded_dataset")
    aug_orig_path = os.path.join(base_path, "augmented_dataset", "original_augmented_dataset")
    aug_down_path = os.path.join(base_path, "augmented_dataset", "downloaded_augmented_dataset")

    species_names = sorted(list(set(list_species_from_folder(orig_path) + list_species_from_folder(down_path))))
    class_to_idx = {species: idx for idx, species in enumerate(species_names)}
    idx_to_class = {idx: species for species, idx in class_to_idx.items()}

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

    train_real, test_real = [], []
    for label, samples in class_to_samples.items():
        random.shuffle(samples)
        n = len(samples)
        if n < min_images_for_test:
            train_real.extend(samples)
        else:
            split_point = max(1, int(n * train_ratio))
            if split_point >= n:
                split_point = n - 1
            train_real.extend(samples[:split_point])
            test_real.extend(samples[split_point:])

    # Match pre-generated augmentations strictly for training samples
    train_keys = {}
    for sample in train_real:
        key = (sample["source"], sample["species"])
        train_keys.setdefault(key, set()).add(normalize_stem(sample["stem"]))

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
            allowed_stems = train_keys.get((source_name, species), set())

            for root_dir, _, files in os.walk(species_dir):
                for fname in sorted(files):
                    if fname.startswith(".") or not fname.lower().endswith(VALID_EXTENSIONS):
                        continue
                    aug_stem = normalize_stem(fname)
                    if aug_stem in allowed_stems or any(aug_stem.startswith(st) for st in allowed_stems):
                        augmented_train.append({
                            "path": os.path.join(root_dir, fname),
                            "label": label,
                            "species": species,
                            "stem": os.path.splitext(fname)[0],
                            "source": source_name + "_augmented"
                        })

    train_samples = train_real + augmented_train
    random.shuffle(train_samples)
    return train_samples, test_real, train_real, species_names, class_to_idx