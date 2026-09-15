# experiments/exp_06_train_rgb_contour_fusion.py
import os
import sys
import argparse
from pathlib import Path
from collections import Counter

# Set root discoverability
sys.path.append(str(Path(__file__).resolve().parents[1]))

import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, TensorDataset, WeightedRandomSampler
import pandas as pd
import numpy as np
from PIL import Image, ImageOps, ImageFile

from config.settings import BASE_PATH, REPORTS_ROOT, SEED, GAIN_THRESHOLD, DEVICE
from utils.dataset import load_dataset_splits, VALID_EXTENSIONS
from utils.contour_extractor import extract_spider_contour
from utils.metrics import generate_experiment_reports
from utils.tracker import SpidexTracker
from models.backbones import get_backbone

ImageFile.LOAD_TRUNCATED_IMAGES = True

BATCH_SIZE = 16
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3
DROPOUT_RATE = 0.3
INPUT_SIZE = 224

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ---------------------------------------------------------
# Dataset Class for Paired RGB + Contour Extraction
# ---------------------------------------------------------
class DualStreamSpiderDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        raw_pil = Image.open(sample["path"])
        raw_pil = ImageOps.exif_transpose(raw_pil).convert("RGB")

        # 1. Structural Contour Extraction
        contour_pil = extract_spider_contour(
            raw_pil,
            target_size=INPUT_SIZE,
            pad_fill=(255, 255, 255),
            invert_contour=True
        )

        # 2. Apply backbone transform
        if self.transform:
            img_rgb = self.transform(raw_pil)
            img_contour = self.transform(contour_pil)
        else:
            img_rgb = raw_pil
            img_contour = contour_pil

        return img_rgb, img_contour, sample["label"]


# ---------------------------------------------------------
# Fusion Head Architectures
# ---------------------------------------------------------
class DualStreamFusionHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, fusion_mode: str = "concat", dropout_p: float = 0.3):
        super().__init__()
        self.fusion_mode = fusion_mode

        if fusion_mode == "concat":
            # Input dimension is 2 * backbone_dim
            fused_dim = in_features * 2
            self.net = nn.Sequential(
                nn.Linear(fused_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(p=dropout_p),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(p=dropout_p),
                nn.Linear(128, num_classes)
            )

        elif fusion_mode == "add":
            # Direct dimension matching
            self.net = nn.Sequential(
                nn.Linear(in_features, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(p=dropout_p),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(p=dropout_p),
                nn.Linear(128, num_classes)
            )

        elif fusion_mode == "gated":
            # Channel-wise attention gate deciding trust between RGB and Contour
            self.gate = nn.Sequential(
                nn.Linear(in_features * 2, in_features),
                nn.Sigmoid()
            )
            self.net = nn.Sequential(
                nn.Linear(in_features, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.Dropout(p=dropout_p),
                nn.Linear(256, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(p=dropout_p),
                nn.Linear(128, num_classes)
            )
        else:
            raise ValueError(f"Unknown fusion mode: {fusion_mode}")

    def forward(self, rgb_feats, contour_feats):
        # L2-normalize incoming feature representations
        f_rgb = rgb_feats / rgb_feats.norm(p=2, dim=-1, keepdim=True)
        f_cnt = contour_feats / contour_feats.norm(p=2, dim=-1, keepdim=True)

        if self.fusion_mode == "concat":
            fused = torch.cat([f_rgb, f_cnt], dim=1)
        elif self.fusion_mode == "add":
            fused = f_rgb + f_cnt
        elif self.fusion_mode == "gated":
            cat_feats = torch.cat([f_rgb, f_cnt], dim=1)
            g = self.gate(cat_feats)
            fused = g * f_rgb + (1.0 - g) * f_cnt

        return self.net(fused)


# ---------------------------------------------------------
# Feature Extraction Helper
# ---------------------------------------------------------
def extract_dual_stream_features(extract_fn, dataset):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    rgb_list, cnt_list, labels_list = [], [], []

    with torch.no_grad():
        for imgs_rgb, imgs_cnt, lbls in loader:
            feats_rgb = extract_fn(imgs_rgb.to(DEVICE))
            feats_cnt = extract_fn(imgs_cnt.to(DEVICE))
            rgb_list.append(feats_rgb.cpu())
            cnt_list.append(feats_cnt.cpu())
            labels_list.append(lbls)

    return (
        torch.cat(rgb_list, dim=0),
        torch.cat(cnt_list, dim=0),
        torch.cat(labels_list, dim=0)
    )


# ---------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train RGB + Contour Dual-Stream Fusion Head.")
    parser.add_argument(
        "--model",
        type=str,
        default="dinov2",
        choices=["dinov2", "openclip", "convnext", "swin", "regnet"],
        help="Base model backbone."
    )
    parser.add_argument(
        "--fusion_mode",
        type=str,
        default="concat",
        choices=["concat", "add", "gated"],
        help="Feature fusion method: concat, add, or gated."
    )
    args = parser.parse_args()

    model_name = args.model.lower()
    fusion_mode = args.fusion_mode.lower()
    exp_name = f"exp_rgb_contour_{fusion_mode}_{model_name}_size{INPUT_SIZE}"
    output_dir = os.path.join(REPORTS_ROOT, exp_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n=======================================================")
    print(f"Dual-Stream Experiment: RGB + Contour Fusion")
    print(f"Backbone: {model_name.upper()} | Fusion Operation: {fusion_mode.upper()}")
    print(f"Output Directory: {output_dir}")
    print(f"=======================================================")

    # 1. Dataset splits
    train_samples, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    # 2. Extract dual-stream features
    extract_fn, eval_transform, feature_dim = get_backbone(model_name, input_size=INPUT_SIZE, device=DEVICE)

    print("Extracting RGB and Contour representations for training split...")
    train_dataset = DualStreamSpiderDataset(train_samples, transform=eval_transform)
    X_train_rgb, X_train_cnt, y_train = extract_dual_stream_features(extract_fn, train_dataset)

    print("Extracting RGB and Contour representations for testing split...")
    test_dataset = DualStreamSpiderDataset(test_real, transform=eval_transform)
    X_test_rgb, X_test_cnt, y_test = extract_dual_stream_features(extract_fn, test_dataset)

    del extract_fn
    torch.cuda.empty_cache()

    # 3. Class-balanced sampler & DataLoaders
    class_counts = Counter(y_train.tolist())
    sample_weights = [1.0 / class_counts[label.item()] for label in y_train]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(
        TensorDataset(X_train_rgb, X_train_cnt, y_train),
        batch_size=BATCH_SIZE,
        sampler=sampler,
        drop_last=True
    )
    test_loader = DataLoader(
        TensorDataset(X_test_rgb, X_test_cnt, y_test),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # 4. Initialize Head, Optimizer, and Loss
    head = DualStreamFusionHead(
        in_features=feature_dim,
        num_classes=num_classes,
        fusion_mode=fusion_mode,
        dropout_p=DROPOUT_RATE
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=4, factor=0.5)

    best_loss = float("inf")
    save_path = os.path.join(output_dir, f"best_{fusion_mode}_fusion_head.pth")

    # 5. Training loop
    print(f"\n--- Training DualStreamFusionHead ({fusion_mode.upper()}) ---")
    for epoch in range(NUM_EPOCHS):
        head.train()
        train_loss = 0.0
        for f_rgb, f_cnt, labels in train_loader:
            f_rgb, f_cnt, labels = f_rgb.to(DEVICE), f_cnt.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = head(f_rgb, f_cnt)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * f_rgb.size(0)

        # Validation
        head.eval()
        val_loss, val_total = 0.0, 0
        with torch.no_grad():
            for f_rgb, f_cnt, labels in test_loader:
                f_rgb, f_cnt, labels = f_rgb.to(DEVICE), f_cnt.to(DEVICE), labels.to(DEVICE)
                logits = head(f_rgb, f_cnt)
                val_loss += criterion(logits, labels).item() * f_rgb.size(0)
                val_total += labels.size(0)

        val_loss /= val_total
        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(head.state_dict(), save_path)

        if (epoch + 1) % 10 == 0 or epoch == NUM_EPOCHS - 1:
            print(f"Epoch [{epoch+1:02d}/{NUM_EPOCHS}] | Train Loss: {train_loss / len(y_train):.4f} | Val Loss: {val_loss:.4f}")

    # 6. Evaluation with best checkpoint
    head.load_state_dict(torch.load(save_path))
    head.eval()

    all_y_true, all_y_pred, records = [], [], []
    image_idx = 0
    with torch.no_grad():
        for f_rgb, f_cnt, labels in test_loader:
            f_rgb, f_cnt = f_rgb.to(DEVICE), f_cnt.to(DEVICE)
            probs = torch.softmax(head(f_rgb, f_cnt), dim=1)
            top_probs, top_indices = torch.topk(probs, k=min(5, num_classes), dim=1)
            predicted = probs.argmax(dim=1)

            all_y_true.extend(labels.tolist())
            all_y_pred.extend(predicted.cpu().tolist())

            for i in range(f_rgb.size(0)):
                true_label = labels[i].item()
                for rank in range(top_probs.size(1)):
                    pred_label = top_indices[i, rank].item()
                    conf = top_probs[i, rank].item()
                    records.append({
                        "image_idx": image_idx,
                        "true_species": species_names[true_label],
                        "rank": rank + 1,
                        "pred_species": species_names[pred_label],
                        "confidence": conf,
                        "confidence_gain": conf - baseline_prob,
                        "is_correct": int(pred_label == true_label)
                    })
                image_idx += 1

    # 7. Generate all 5 standardized reports
    generate_experiment_reports(
        records_df=pd.DataFrame(records),
        all_y_true=all_y_true,
        all_y_pred=all_y_pred,
        species_names=species_names,
        train_real=train_real,
        output_dir=output_dir,
        model_title=f"{model_name.upper()} RGB+Contour ({fusion_mode.upper()})",
        gain_threshold=GAIN_THRESHOLD
    )

    # 8. MLflow & JSON tracking
    acc = (np.array(all_y_true) == np.array(all_y_pred)).mean()
    tracker = SpidexTracker()
    tracker.log_experiment(
        experiment_name=exp_name,
        hyperparameters={
            "backbone": model_name,
            "fusion_mode": fusion_mode,
            "head_type": "DualStreamFusionHead",
            "feature_dim": feature_dim,
            "dropout": DROPOUT_RATE,
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "epochs": NUM_EPOCHS,
            "input_size": INPUT_SIZE
        },
        metrics={
            "test_accuracy": float(acc),
            "best_val_loss": float(best_loss),
            "test_samples": len(test_real)
        },
        species_names=species_names,
        train_samples=train_samples,
        test_real=test_real,
        output_dir=output_dir,
        head_module=head
    )


if __name__ == "__main__":
    main()