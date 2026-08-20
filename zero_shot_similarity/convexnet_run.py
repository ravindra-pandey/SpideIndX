# Spidex/latent_matching/convnext_latent_runner.py
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import random
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import ImageFile
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.models import ConvNeXt_Base_Weights

from utils.dataset import load_dataset_splits, DorsalSpiderDataset
from utils.metrics import generate_experiment_reports

ImageFile.LOAD_TRUNCATED_IMAGES = True

BASE_PATH = "/content/spidex-dataset"
REPORTS_ROOT = "/content/drive/MyDrive/spidex-reports"
OUTPUT_DIR = os.path.join(REPORTS_ROOT, "convnext_latent")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GAIN_THRESHOLD = 0.25
TEMPERATURE = 0.07


def main():
    print(f"Device: {DEVICE}", flush=True)

    train_samples, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    print(f"Species count: {num_classes}", flush=True)
    print(f"Total training representations (Real + Aug): {len(train_samples)}", flush=True)
    print(f"Total test samples (Real only): {len(test_real)}", flush=True)

    weights = ConvNeXt_Base_Weights.DEFAULT
    preprocess = weights.transforms()

    train_loader = DataLoader(
        DorsalSpiderDataset(train_samples, transform=preprocess),
        batch_size=16,
        shuffle=False,
        num_workers=2
    )
    test_loader = DataLoader(
        DorsalSpiderDataset(test_real, transform=preprocess),
        batch_size=16,
        shuffle=False,
        num_workers=2
    )

    print("Loading pre-trained ConvNeXt-Base backbone...", flush=True)
    model = models.convnext_base(weights=weights).to(DEVICE)
    # Strip the final classification layer to extract 1024D pooled vectors
    model.classifier[2] = nn.Identity()
    model.eval()

    print("Extracting train set embeddings & computing class prototypes...", flush=True)
    class_prototypes = {i: [] for i in range(num_classes)}

    with torch.no_grad():
        for imgs, labels in train_loader:
            imgs = imgs.to(DEVICE)
            feats = model(imgs)
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            for feat, label in zip(feats, labels):
                class_prototypes[label.item()].append(feat.cpu())

    feature_dim = feats.shape[-1]
    proto_matrix = torch.stack([
        torch.stack(class_prototypes[c]).mean(dim=0) if len(class_prototypes[c]) > 0 else torch.zeros(feature_dim)
        for c in range(num_classes)
    ]).to(DEVICE)
    proto_matrix = proto_matrix / proto_matrix.norm(p=2, dim=-1, keepdim=True)

    torch.save(
        {
            "proto_matrix": proto_matrix.cpu(),
            "species_names": species_names,
            "class_to_idx": class_to_idx,
        },
        os.path.join(OUTPUT_DIR, "class_prototypes.pt"),
    )

    print("Running similarity inference on test set...", flush=True)
    all_y_true, all_y_pred, records = [], [], []
    image_idx = 0

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            feats = model(imgs)
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)

            sims = torch.mm(feats, proto_matrix.T) / TEMPERATURE
            probs = torch.softmax(sims, dim=1)

            top_probs, top_indices = torch.topk(probs, k=min(5, num_classes), dim=1)
            _, predicted = probs.max(1)

            all_y_true.extend(labels.cpu().numpy().tolist())
            all_y_pred.extend(predicted.cpu().numpy().tolist())

            for i in range(imgs.size(0)):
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
        output_dir=OUTPUT_DIR,
        model_title="ConvNeXt-Base Latent Prototype Similarity",
        gain_threshold=GAIN_THRESHOLD
    )


if __name__ == "__main__":
    main()