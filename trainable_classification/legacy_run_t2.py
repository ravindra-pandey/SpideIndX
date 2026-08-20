import os
import sys
from pathlib import Path
from collections import Counter

# Automatically add the project root (Spidex/) to sys.path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import random
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

# Import modular project utilities
from utils.dataset import load_dataset_splits, DorsalSpiderDataset, ResizeWithPadding
from utils.metrics import generate_experiment_reports

ImageFile.LOAD_TRUNCATED_IMAGES = True

# --- PATH CONFIGURATION ---
BASE_PATH = "/content/drive/MyDrive/spidex-dataset"
REPORTS_ROOT = "/content/drive/MyDrive/spidex-reports"
OUTPUT_DIR = os.path.join(REPORTS_ROOT, "legacy_t2_resnet50")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GAIN_THRESHOLD = 0.25

# --- EXACT T2 AUGMENTATION TRANSFORMS ---
train_transform = transforms.Compose([
    ResizeWithPadding(size=224, fill=(255, 255, 255)),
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
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    ResizeWithPadding(size=224, fill=(255, 255, 255)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --- EXACT T2 ARCHITECTURE (NO DROPOUT) ---
class HabitusFusionNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        backbone = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        self.feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.encoder = backbone

        self.dorsal_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

        # Exact T2 projection: NO dropout layer
        self.projection = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 68)
        )

        self.classifier = nn.Linear(68, num_classes)

    def forward(self, views):
        dorsal = views["dorsal"]
        batch_size = dorsal.size(0)
        device = dorsal.device

        dorsal_features = self.encoder(dorsal)
        dorsal_emb = self.dorsal_head(dorsal_features)

        frontal_emb = torch.zeros(batch_size, 64, device=device)
        ventral_emb = torch.zeros(batch_size, 32, device=device)
        lateral_emb = torch.zeros(batch_size, 32, device=device)

        habitus_256 = torch.cat(
            [
                dorsal_emb,
                frontal_emb,
                ventral_emb,
                lateral_emb
            ],
            dim=1
        )

        sample_embedding = self.projection(habitus_256)
        logits = self.classifier(sample_embedding)

        return logits, sample_embedding


def main():
    print(f"Device: {DEVICE}", flush=True)

    train_samples, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    print(f"Species count: {num_classes}", flush=True)
    print(f"Total training images (Real + Aug): {len(train_samples)}", flush=True)
    print(f"Total test images (Real only): {len(test_real)}", flush=True)

    batch_size = 16

    train_dataset = DorsalSpiderDataset(train_samples, transform=train_transform)
    test_dataset = DorsalSpiderDataset(test_real, transform=test_transform)

    train_labels = [sample["label"] for sample in train_samples]
    class_counts = Counter(train_labels)

    sample_weights = [1.0 / class_counts[label] for label in train_labels]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=2,
        drop_last=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )

    model = HabitusFusionNet(num_classes).to(DEVICE)

    # Freeze the whole backbone, unfreeze only layer4 (exact T2 setup)
    for param in model.encoder.parameters():
        param.requires_grad = False
    for param in model.encoder.layer4.parameters():
        param.requires_grad = True

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    optimizer = torch.optim.Adam([
        {"params": filter(lambda p: p.requires_grad, model.encoder.parameters()), "lr": 1e-5},
        {"params": model.dorsal_head.parameters(), "lr": 1e-4},
        {"params": model.projection.parameters(), "lr": 1e-4},
        {"params": model.classifier.parameters(), "lr": 1e-4},
    ], weight_decay=1e-3)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=3,
        factor=0.5
    )

    num_epochs = 25
    save_path = os.path.join(OUTPUT_DIR, "habitus_dorsal_only_best_sampler_smooth.pth")
    best_test_loss = float("inf")
    best_test_acc = 0.0

    print("\n--- Training started (T2 Configuration) ---", flush=True)

    for epoch in range(num_epochs):
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            logits, embeddings = model({"dorsal": images})
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, predicted = logits.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

        avg_train_loss = train_loss / train_total
        train_acc = train_correct / train_total

        model.eval()

        test_loss = 0.0
        test_correct = 0
        test_total = 0
        top5_correct = 0

        if len(test_loader) > 0:
            with torch.no_grad():
                for images, labels in test_loader:
                    images = images.to(DEVICE)
                    labels = labels.to(DEVICE)

                    logits, embeddings = model({"dorsal": images})
                    loss = criterion(logits, labels)

                    test_loss += loss.item() * images.size(0)
                    _, predicted = logits.max(1)
                    test_total += labels.size(0)
                    test_correct += predicted.eq(labels).sum().item()

                    k = min(5, logits.size(1))
                    _, top5_pred = logits.topk(k, dim=1)
                    top5_correct += top5_pred.eq(labels.view(-1, 1)).sum().item()

            avg_test_loss = test_loss / test_total
            test_acc = test_correct / test_total
            top5_acc = top5_correct / test_total
        else:
            avg_test_loss = 0.0
            test_acc = 0.0
            top5_acc = 0.0

        scheduler.step(avg_test_loss)

        current_lrs = [group["lr"] for group in optimizer.param_groups]

        if test_total > 0 and avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            best_test_acc = test_acc

            torch.save({
                "model_state_dict": model.state_dict(),
                "species_names": species_names,
                "class_to_idx": class_to_idx,
                "epoch": epoch + 1,
                "embedding_dim": 68,
                "habitus_dim": 256
            }, save_path)

            tag = "best saved"
        else:
            tag = ""

        print(
            f"Epoch {epoch + 1:02d}/{num_epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Train Acc: {train_acc:.4f} | "
            f"Test Loss: {avg_test_loss:.4f} | "
            f"Test Acc: {test_acc:.4f} | "
            f"Top-5 Acc: {top5_acc:.4f} | "
            f"LRs: {[round(lr, 7) for lr in current_lrs]} | "
            f"{tag}",
            flush=True
        )

    print("\nTraining complete.", flush=True)
    print(f"Best Test Loss: {best_test_loss:.4f}", flush=True)
    print(f"Best Test Acc: {best_test_acc:.4f}", flush=True)
    print(f"Saved to: {save_path}", flush=True)

    # --- INFERENCE ON TEST SET USING BEST SAVED MODEL ---
    checkpoint = torch.load(save_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_y_true = []
    all_y_pred = []
    records = []
    image_idx = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            logits, _ = model({"dorsal": images})
            probs = torch.softmax(logits, dim=1)

            top_probs, top_indices = torch.topk(probs, k=min(5, len(species_names)), dim=1)
            _, predicted = logits.max(1)

            all_y_true.extend(labels.cpu().numpy().tolist())
            all_y_pred.extend(predicted.cpu().numpy().tolist())

            for i in range(images.size(0)):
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
                        "is_correct": int(pred_label == true_label)
                    })
                image_idx += 1

    df_records = pd.DataFrame(records)

    # Generate and export all 5 analytical reports (Classification report, Confusion matrix, Gain log, Table 1, Table 2)
    generate_experiment_reports(
        records_df=df_records,
        all_y_true=all_y_true,
        all_y_pred=all_y_pred,
        species_names=species_names,
        train_real=train_real,
        output_dir=OUTPUT_DIR,
        model_title="Legacy T2 ResNet-50 (No Dropout)",
        gain_threshold=GAIN_THRESHOLD
    )


if __name__ == "__main__":
    main()