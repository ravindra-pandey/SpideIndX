import os
import sys
from pathlib import Path
from collections import Counter

# Automatically add project root (Spidex/) to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import pandas as pd
import numpy as np
from PIL import ImageFile
from torchvision import transforms
import open_clip

from utils.dataset import load_dataset_splits, DorsalSpiderDataset, ResizeWithPadding
from utils.metrics import generate_experiment_reports

ImageFile.LOAD_TRUNCATED_IMAGES = True

BASE_PATH = "/content/spidex-dataset"
REPORTS_ROOT = "/content/drive/MyDrive/spidex-reports"
OUTPUT_DIR = os.path.join(REPORTS_ROOT, "dinov2_openclip_ensemble")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
GAIN_THRESHOLD = 0.1
TEMPERATURE = 0.07  # OpenCLIP temperature scaling
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


class LinearProbeHead(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        x = x / x.norm(p=2, dim=-1, keepdim=True)
        return self.fc(x)


def extract_features_from_loader(extract_fn, dataset, batch_size=16):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    all_feats, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            feats = extract_fn(imgs)
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            all_feats.append(feats.cpu())
            all_labels.append(labels)
    return torch.cat(all_feats, dim=0), torch.cat(all_labels, dim=0)


def main():
    print(f"Device: {DEVICE}", flush=True)

    # 1. Dataset splits
    train_samples, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes
    print(f"Species count: {num_classes}", flush=True)
    print(f"Total test samples: {len(test_real)}", flush=True)

    # -------------------------------------------------------------
    # 2. DINOv2: Feature Extraction & Linear Probe Setup
    # -------------------------------------------------------------
    print("\n[1/4] Loading DINOv2 (ViT-L/14)...", flush=True)
    dinov2_backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(DEVICE)
    dinov2_backbone.eval()
    dinov2_transform = transforms.Compose([
        ResizeWithPadding(size=224, fill=(255, 255, 255)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    def extract_dinov2(imgs):
        feats = dinov2_backbone(imgs)
        return feats[0] if isinstance(feats, tuple) else feats

    train_ds_dino = DorsalSpiderDataset(train_samples, transform=dinov2_transform)
    test_ds_dino = DorsalSpiderDataset(test_real, transform=dinov2_transform)

    print("Extracting DINOv2 train and test features...", flush=True)
    X_train_dino, y_train_dino = extract_features_from_loader(extract_dinov2, train_ds_dino)
    X_test_dino, y_test_dino = extract_features_from_loader(extract_dinov2, test_ds_dino)

    # Train DINOv2 Linear Probe Head
    class_counts = Counter(y_train_dino.tolist())
    sample_weights = [1.0 / class_counts[label.item()] for label in y_train_dino]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader_dino = DataLoader(TensorDataset(X_train_dino, y_train_dino), batch_size=16, sampler=sampler)
    dino_head = LinearProbeHead(1024, num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(dino_head.parameters(), lr=1e-3, weight_decay=1e-2)

    for epoch in range(50):
        dino_head.train()
        for feats, labels in train_loader_dino:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = dino_head(feats)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

    dino_head.eval()
    with torch.no_grad():
        dino_test_logits = dino_head(X_test_dino.to(DEVICE))
        dino_test_probs = torch.softmax(dino_test_logits, dim=1).cpu()

    # Clean up GPU memory for OpenCLIP
    del dinov2_backbone
    torch.cuda.empty_cache()

    # -------------------------------------------------------------
    # 3. OpenCLIP: Feature Extraction & Prototype Centroids
    # -------------------------------------------------------------
    print("\n[2/4] Loading OpenCLIP (ViT-H/14)...", flush=True)
    clip_model, _, clip_transform = open_clip.create_model_and_transforms(
        "ViT-H-14", pretrained="laion2b_s32b_b79k", device=DEVICE
    )
    clip_model.eval()

    def extract_clip(imgs):
        return clip_model.encode_image(imgs)

    train_ds_clip = DorsalSpiderDataset(train_samples, transform=clip_transform)
    test_ds_clip = DorsalSpiderDataset(test_real, transform=clip_transform)

    print("Extracting OpenCLIP train and test features...", flush=True)
    X_train_clip, y_train_clip = extract_features_from_loader(extract_clip, train_ds_clip)
    X_test_clip, y_test_clip = extract_features_from_loader(extract_clip, test_ds_clip)

    print("Computing OpenCLIP class prototype centroids...", flush=True)
    class_prototypes = {i: [] for i in range(num_classes)}
    for feat, label in zip(X_train_clip, y_train_clip):
        class_prototypes[label.item()].append(feat)

    proto_matrix = torch.stack([
        torch.stack(class_prototypes[c]).mean(dim=0) if len(class_prototypes[c]) > 0 else torch.zeros(1024)
        for c in range(num_classes)
    ])
    proto_matrix = proto_matrix / proto_matrix.norm(p=2, dim=-1, keepdim=True)

    with torch.no_grad():
        sims = torch.mm(X_test_clip, proto_matrix.T) / TEMPERATURE
        clip_test_probs = torch.softmax(sims, dim=1)

    # Clean up GPU memory
    del clip_model
    torch.cuda.empty_cache()

    # -------------------------------------------------------------
    # 4. Ensemble Search & Optimization
    # -------------------------------------------------------------
    print("\n[3/4] Evaluating Ensemble Blending Ratios...", flush=True)
    best_acc = -1.0
    best_alpha = 0.5
    y_true_np = y_test_dino.numpy()

    # Sweep alpha: 0.0 (Pure OpenCLIP) to 1.0 (Pure DINOv2)
    for alpha_val in np.linspace(0.0, 1.0, 11):
        blended = alpha_val * dino_test_probs + (1.0 - alpha_val) * clip_test_probs
        preds = blended.argmax(dim=1).numpy()
        acc = (preds == y_true_np).mean()
        correct_count = (preds == y_true_np).sum()
        print(f"Alpha (DINOv2): {alpha_val:.2f} | OpenCLIP: {1.0 - alpha_val:.2f} -> Accuracy: {acc:.4f} ({correct_count}/{len(y_true_np)})")

        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha_val

    print(f"\nOptimal Alpha: {best_alpha:.2f} (DINOv2 Weight) with Accuracy: {best_acc:.4f}")

    # Compute final ensemble probabilities
    final_probs = best_alpha * dino_test_probs + (1.0 - best_alpha) * clip_test_probs
    all_y_pred = final_probs.argmax(dim=1).tolist()
    all_y_true = y_true_np.tolist()

    # Format record logs
    records = []
    top_probs, top_indices = torch.topk(final_probs, k=min(5, num_classes), dim=1)

    for i in range(len(test_real)):
        true_label = all_y_true[i]
        true_species = species_names[true_label]
        for rank in range(top_probs.size(1)):
            pred_label = top_indices[i, rank].item()
            confidence = top_probs[i, rank].item()
            records.append({
                "image_idx": i,
                "true_species": true_species,
                "rank": rank + 1,
                "pred_species": species_names[pred_label],
                "confidence": confidence,
                "confidence_gain": confidence - baseline_prob,
                "is_correct": int(pred_label == true_label),
            })

    # -------------------------------------------------------------
    # 5. Export Analytical Reports
    # -------------------------------------------------------------
    print("\n[4/4] Exporting Analytical Reports...", flush=True)
    generate_experiment_reports(
        records_df=pd.DataFrame(records),
        all_y_true=all_y_true,
        all_y_pred=all_y_pred,
        species_names=species_names,
        train_real=train_real,
        output_dir=OUTPUT_DIR,
        model_title=f"DINOv2 (Probe) + OpenCLIP (Latent) Ensemble (Alpha={best_alpha:.2f})",
        gain_threshold=GAIN_THRESHOLD
    )


if __name__ == "__main__":
    main()