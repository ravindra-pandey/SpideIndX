"""Frozen-backbone features: larger extraction batches and a disk cache.

The cached tensors are the raw backbone outputs, in dataset order. Callers
apply the same normalization they used before. Training batch size is not
involved here, so the number of optimizer steps does not change.
"""

import hashlib
import os

import torch
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageOps

from config.settings import DEVICE, REPORTS_ROOT
from models.backbones import get_backbone
from utils.contour_extractor import extract_spider_contour
from utils.dataset import DorsalSpiderDataset

_HEAVY_MODELS = {"openclip", "convnextv2"}
_RGB_KEYS = ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test", "feature_dim")
_CONTOUR_KEYS = (
    "X_train_cnt",
    "y_train",
    "X_val_cnt",
    "y_val",
    "X_test_cnt",
    "y_test",
    "feature_dim",
)


def default_extract_batch_size(model_name: str) -> int:
    if model_name in _HEAVY_MODELS:
        return 16
    return 32


def l2_normalize(features: torch.Tensor) -> torch.Tensor:
    return features / features.norm(p=2, dim=-1, keepdim=True)


def _split_hash(train_samples, val_real, test_real) -> str:
    parts = []
    for name, rows in (("train", train_samples), ("val", val_real), ("test", test_real)):
        paths = "\n".join(sorted(sample["path"] for sample in rows))
        parts.append(f"{name}\n{paths}")
    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()
    return digest[:12]


def _cache_path(kind: str, model_name: str, input_size: int, split_hash: str) -> str:
    include_size = kind == "contour" or model_name == "dinov2"
    size_part = f"_s{input_size}" if include_size else ""
    directory = os.path.join(REPORTS_ROOT, "feature_cache")
    os.makedirs(directory, exist_ok=True)
    return os.path.join(directory, f"{kind}_{model_name}{size_part}_{split_hash}.pt")


def _load_payload(path: str, keys: tuple) -> dict | None:
    if not os.path.isfile(path):
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    except Exception as exc:
        print(f"Ignoring unreadable feature cache {path}: {exc}")
        return None
    if any(key not in payload for key in keys):
        print(f"Ignoring incomplete feature cache {path}")
        return None
    payload["feature_dim"] = int(payload["feature_dim"])
    return payload


def _save_payload(path: str, payload: dict) -> None:
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _feature_loader(dataset, batch_size: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )


def extract_raw_features(extract_fn, dataset, batch_size: int):
    loader = _feature_loader(dataset, batch_size)
    feats_list, labels_list = [], []
    with torch.no_grad():
        for batch in loader:
            images, labels = batch[0], batch[-1]
            feats = extract_fn(images.to(DEVICE, non_blocking=torch.cuda.is_available()))
            feats_list.append(feats.cpu())
            labels_list.append(labels if torch.is_tensor(labels) else torch.tensor(labels))
    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)


def _extract_pair(extract_fn, dataset, batch_size: int):
    loader = _feature_loader(dataset, batch_size)
    rgb_list, cnt_list, labels_list = [], [], []
    with torch.no_grad():
        for imgs_rgb, imgs_cnt, labels in loader:
            non_blocking = torch.cuda.is_available()
            rgb_list.append(extract_fn(imgs_rgb.to(DEVICE, non_blocking=non_blocking)).cpu())
            cnt_list.append(extract_fn(imgs_cnt.to(DEVICE, non_blocking=non_blocking)).cpu())
            labels_list.append(labels)
    return (
        torch.cat(rgb_list, dim=0),
        torch.cat(cnt_list, dim=0),
        torch.cat(labels_list, dim=0),
    )


class _ContourDataset(Dataset):
    """Contour images only. Matches the contour branch of the fusion dataset."""

    def __init__(self, samples, input_size: int, transform):
        self.samples = samples
        self.input_size = input_size
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        raw = ImageOps.exif_transpose(Image.open(sample["path"])).convert("RGB")
        contour = extract_spider_contour(
            raw, target_size=self.input_size, pad_fill=(255, 255, 255), invert_contour=True
        )
        if self.transform:
            contour = self.transform(contour)
        return contour, sample["label"]


def load_or_extract_rgb(model_name, input_size, batch_size, train_samples, val_real, test_real):
    split_hash = _split_hash(train_samples, val_real, test_real)
    path = _cache_path("rgb", model_name, input_size, split_hash)
    cached = _load_payload(path, _RGB_KEYS)
    if cached is not None:
        print(f"RGB feature cache hit: {path}")
        return (
            cached["X_train"], cached["y_train"],
            cached["X_val"], cached["y_val"],
            cached["X_test"], cached["y_test"],
            cached["feature_dim"],
        )

    print(f"Extracting {model_name} RGB features with batch {batch_size}...")
    extract_fn, eval_transform, feature_dim = get_backbone(model_name, input_size=input_size, device=DEVICE)
    X_train, y_train = extract_raw_features(
        extract_fn, DorsalSpiderDataset(train_samples, transform=eval_transform), batch_size
    )
    X_val, y_val = extract_raw_features(
        extract_fn, DorsalSpiderDataset(val_real, transform=eval_transform), batch_size
    )
    X_test, y_test = extract_raw_features(
        extract_fn, DorsalSpiderDataset(test_real, transform=eval_transform), batch_size
    )
    del extract_fn
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _save_payload(path, {
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "feature_dim": torch.tensor(feature_dim),
    })
    print(f"Saved RGB feature cache: {path}")
    return X_train, y_train, X_val, y_val, X_test, y_test, int(feature_dim)


def load_or_extract_contour(model_name, input_size, batch_size, train_samples, val_real, test_real):
    """RGB features come from the shared cache. Contour features have their own file."""
    split_hash = _split_hash(train_samples, val_real, test_real)
    rgb_path = _cache_path("rgb", model_name, input_size, split_hash)
    cnt_path = _cache_path("contour", model_name, input_size, split_hash)
    rgb = _load_payload(rgb_path, _RGB_KEYS)
    cnt = _load_payload(cnt_path, _CONTOUR_KEYS)
    if rgb is not None and cnt is not None:
        print(f"RGB feature cache hit: {rgb_path}")
        print(f"Contour feature cache hit: {cnt_path}")
        return (
            rgb["X_train"], cnt["X_train_cnt"], rgb["y_train"],
            rgb["X_val"], cnt["X_val_cnt"], rgb["y_val"],
            rgb["X_test"], cnt["X_test_cnt"], rgb["y_test"],
            rgb["feature_dim"],
        )

    print(f"Extracting {model_name} contour features with batch {batch_size}...")
    extract_fn, eval_transform, feature_dim = get_backbone(model_name, input_size=input_size, device=DEVICE)

    if rgb is None:
        print(f"Extracting {model_name} RGB features with batch {batch_size}...")
        X_train, y_train = extract_raw_features(
            extract_fn, DorsalSpiderDataset(train_samples, transform=eval_transform), batch_size
        )
        X_val, y_val = extract_raw_features(
            extract_fn, DorsalSpiderDataset(val_real, transform=eval_transform), batch_size
        )
        X_test, y_test = extract_raw_features(
            extract_fn, DorsalSpiderDataset(test_real, transform=eval_transform), batch_size
        )
        rgb = {
            "X_train": X_train, "y_train": y_train,
            "X_val": X_val, "y_val": y_val,
            "X_test": X_test, "y_test": y_test,
            "feature_dim": feature_dim,
        }
        _save_payload(rgb_path, {**rgb, "feature_dim": torch.tensor(feature_dim)})
        print(f"Saved RGB feature cache: {rgb_path}")

    if cnt is None:
        X_train_cnt, y_train = extract_raw_features(
            extract_fn, _ContourDataset(train_samples, input_size, eval_transform), batch_size
        )
        X_val_cnt, y_val = extract_raw_features(
            extract_fn, _ContourDataset(val_real, input_size, eval_transform), batch_size
        )
        X_test_cnt, y_test = extract_raw_features(
            extract_fn, _ContourDataset(test_real, input_size, eval_transform), batch_size
        )
        cnt = {
            "X_train_cnt": X_train_cnt, "y_train": y_train,
            "X_val_cnt": X_val_cnt, "y_val": y_val,
            "X_test_cnt": X_test_cnt, "y_test": y_test,
            "feature_dim": feature_dim,
        }
        _save_payload(cnt_path, {**cnt, "feature_dim": torch.tensor(feature_dim)})
        print(f"Saved contour feature cache: {cnt_path}")

    del extract_fn
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (
        rgb["X_train"], cnt["X_train_cnt"], rgb["y_train"],
        rgb["X_val"], cnt["X_val_cnt"], rgb["y_val"],
        rgb["X_test"], cnt["X_test_cnt"], rgb["y_test"],
        int(rgb["feature_dim"]),
    )
