import os
import sys
import argparse
from pathlib import Path
from collections import Counter

# Automatically add project root (Spidex/) to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import pandas as pd
from PIL import ImageFile
from torchvision import models, transforms
from torchvision.models import ConvNeXt_Base_Weights, RegNet_Y_16GF_Weights, Swin_V2_B_Weights
import open_clip

from utils.dataset import load_dataset_splits, DorsalSpiderDataset, ResizeWithPadding
from utils.metrics import generate_experiment_reports

ImageFile.LOAD_TRUNCATED_IMAGES = True

BASE_PATH = "/content/spidex-dataset"
REPORTS_ROOT = "/content/drive/MyDrive/spidex-reports"
SEED = 42
GAIN_THRESHOLD = 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(SEED)
torch.manual_seed(SEED)


class TwoLayerMLPHead(nn.Module):
    def __init__(self, in_features, num_classes, hidden_dim=256, dropout_p=0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        x = x / x.norm(p=2, dim=-1, keepdim=True)
        return self.net(x)


def get_backbone_and_transform(model_name):
    if model_name == "dinov2":
        backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(DEVICE)
        backbone.eval()
        feature_dim = 1024
        eval_transform = transforms.Compose([
            ResizeWithPadding(size=224, fill=(255, 255, 255)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        def extract_fn(imgs):
            feats = backbone(imgs)
            return feats[0] if isinstance(feats, tuple) else feats

    elif model_name == "openclip":
        model, _, eval_transform = open_clip.create_model_and_transforms(
            "ViT-H-14", pretrained="laion2b_s32b_b79k", device=DEVICE
        )
        model.eval()
        feature_dim = 1024

        def extract_fn(imgs):
            return model.encode_image(imgs)

    elif model_name == "convnext":
        weights = ConvNeXt_Base_Weights.DEFAULT
        eval_transform = weights.transforms()
        backbone = models.convnext_base(weights=weights).to(DEVICE)
        backbone.classifier[2] = nn.Identity()
        backbone.eval()
        feature_dim = 1024

        def extract_fn(imgs):
            return backbone(imgs)

    elif model_name == "swin":
        weights = Swin_V2_B_Weights.DEFAULT
        eval_transform = weights.transforms()
        backbone = models.swin_v2_b(weights=weights).to(DEVICE)
        backbone.head = nn.Identity()
        backbone.eval()
        feature_dim = 1024

        def extract_fn(imgs):
            return backbone(imgs)

    elif model_name == "regnet":
        weights = RegNet_Y_16GF_Weights.DEFAULT
        eval_transform = weights.transforms()
        backbone = models.regnet_y_16gf(weights=weights).to(DEVICE)
        backbone.fc = nn.Identity()
        backbone.eval()
        feature_dim = 3024

        def extract_fn(imgs):
            return backbone(imgs)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

    return extract_fn, eval_transform, feature_dim


def extract_features(extract_fn, dataset, batch_size=16):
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


def train_eval_mlp(model_name):
    output_dir = os.path.join(REPORTS_ROOT, f"{model_name}_twolayer_mlp")
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n=======================================================")
    print(f"Running Two-Layer MLP for: {model_name.upper()}")
    print(f"Output: {output_dir}")
    print(f"=======================================================")

    train_samples, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    extract_fn, eval_transform, feature_dim = get_backbone_and_transform(model_name)

    train_dataset = DorsalSpiderDataset(train_samples, transform=eval_transform)
    test_dataset = DorsalSpiderDataset(test_real, transform=eval_transform)

    print("Extracting frozen feature representations...")
    X_train, y_train = extract_features(extract_fn, train_dataset)
    X_test, y_test = extract_features(extract_fn, test_dataset)

    # Balanced Sampler for cached training tensors
    class_counts = Counter(y_train.tolist())
    sample_weights = [1.0 / class_counts[label.item()] for label in y_train]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16, sampler=sampler, drop_last=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=16, shuffle=False)

    head = TwoLayerMLPHead(feature_dim, num_classes, hidden_dim=256, dropout_p=0.4).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    best_loss = float("inf")
    save_path = os.path.join(output_dir, "best_twolayer_head.pth")

    for epoch in range(50):
        head.train()
        train_loss, correct, total = 0.0, 0, 0
        for feats, labels in train_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = head(feats)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * feats.size(0)
            correct += logits.argmax(dim=1).eq(labels).sum().item()
            total += labels.size(0)

        head.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for feats, labels in test_loader:
                feats, labels = feats.to(DEVICE), labels.to(DEVICE)
                logits = head(feats)
                loss = criterion(logits, labels)
                val_loss += loss.item() * feats.size(0)
                val_correct += logits.argmax(dim=1).eq(labels).sum().item()
                val_total += labels.size(0)

        val_loss = val_loss / val_total
        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(head.state_dict(), save_path)

    head.load_state_dict(torch.load(save_path))
    head.eval()

    all_y_true, all_y_pred, records = [], [], []
    image_idx = 0
    with torch.no_grad():
        for feats, labels in test_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            logits = head(feats)
            probs = torch.softmax(logits, dim=1)
            top_probs, top_indices = torch.topk(probs, k=min(5, num_classes), dim=1)
            predicted = logits.argmax(dim=1)

            all_y_true.extend(labels.cpu().tolist())
            all_y_pred.extend(predicted.cpu().tolist())

            for i in range(feats.size(0)):
                true_label = labels[i].item()
                true_species = species_names[true_label]
                for rank in range(top_probs.size(1)):
                    pred_label = top_indices[i, rank].item()
                    confidence = top_probs[i, rank].item()
                    records.append({
                        "image_idx": image_idx,
                        "true_species": true_species,
                        "rank": rank + 1,
                        "pred_species": species_names[pred_label],
                        "confidence": confidence,
                        "confidence_gain": confidence - baseline_prob,
                        "is_correct": int(pred_label == true_label),
                    })
                image_idx += 1

    generate_experiment_reports(
        records_df=pd.DataFrame(records),
        all_y_true=all_y_true,
        all_y_pred=all_y_pred,
        species_names=species_names,
        train_real=train_real,
        output_dir=output_dir,
        model_title=f"{model_name.upper()} - Two-Layer MLP",
        gain_threshold=GAIN_THRESHOLD
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="all", choices=["all", "dinov2", "openclip", "convnext", "swin", "regnet"])
    args = parser.parse_args()

    targets = ["dinov2", "openclip", "convnext", "swin", "regnet"] if args.model == "all" else [args.model]
    for target in targets:
        train_eval_mlp(target)