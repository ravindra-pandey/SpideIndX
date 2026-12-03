"""
This experiment performs zero-shot classification using latent prototype (embedding's mean per class) matching.
It extracts image features from a frozen backbone for all training images and averages
them to create a single representative 'prototype' vector for each spider species.
During testing, a new image's feature vector is compared against all class prototypes
using cosine similarity, and temperature scaling is applied to convert these similarity
scores into class probabilities without requiring any neural network training.
"""

import os
import sys
import argparse
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import random
import torch
import numpy as np
import pandas as pd
from PIL import ImageFile
from torch.utils.data import DataLoader

from config.settings import BASE_PATH, REPORTS_ROOT, SEED, GAIN_THRESHOLD, TEMPERATURE, DEVICE
from utils.dataset import load_dataset_splits, DorsalSpiderDataset
from utils.metrics import generate_experiment_reports
from utils.tracker import SpidexTracker
from models.backbones import get_backbone

ImageFile.LOAD_TRUNCATED_IMAGES = True
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def run_latent_experiment(model_name: str, input_size: int = 518, exp_name: str = "01_Latent_Prototypes"):
    run_name = f"proto_{model_name}_size{input_size}"
    output_dir = os.path.join(REPORTS_ROOT, run_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n=======================================================")
    print(f"Experiment: {exp_name}")
    print(f"Run: {run_name}")
    print(f"Output Directory: {output_dir}")
    print(f"=======================================================")

    train_samples, val_real, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    extract_fn, eval_transform, feature_dim = get_backbone(model_name, input_size=input_size, device=DEVICE)

    train_loader = DataLoader(DorsalSpiderDataset(train_samples, transform=eval_transform), batch_size=16, shuffle=False, num_workers=2)
    test_loader = DataLoader(DorsalSpiderDataset(test_real, transform=eval_transform), batch_size=16, shuffle=False, num_workers=2)

    print("Extracting train set embeddings & computing class prototypes...", flush=True)
    class_prototypes = {i: [] for i in range(num_classes)}
    with torch.no_grad():
        for imgs, labels in train_loader:
            imgs = imgs.to(DEVICE)
            feats = extract_fn(imgs)
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            for feat, label in zip(feats, labels):
                class_prototypes[label.item()].append(feat.cpu())

    proto_matrix = torch.stack([
        torch.stack(class_prototypes[c]).mean(dim=0) if len(class_prototypes[c]) > 0 else torch.zeros(feature_dim)
        for c in range(num_classes)
    ]).to(DEVICE)
    proto_matrix = proto_matrix / proto_matrix.norm(p=2, dim=-1, keepdim=True)

    torch.save(
        {"proto_matrix": proto_matrix.cpu(), "species_names": species_names, "class_to_idx": class_to_idx},
        os.path.join(output_dir, "class_prototypes.pt")
    )

    print("Running similarity inference on test set...", flush=True)
    all_y_true, all_y_pred, all_y_probs, records = [], [], [], []
    image_idx = 0

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            feats = extract_fn(imgs)
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            sims = torch.mm(feats, proto_matrix.T) / TEMPERATURE
            probs = torch.softmax(sims, dim=1)

            top_probs, top_indices = torch.topk(probs, k=min(5, num_classes), dim=1)
            predicted = probs.argmax(dim=1)

            all_y_true.extend(labels.cpu().tolist())
            all_y_pred.extend(predicted.cpu().tolist())
            all_y_probs.extend(probs.cpu().numpy().tolist())

            for i in range(imgs.size(0)):
                true_label = labels[i].item()
                for rank in range(top_probs.size(1)):
                    pred_label = top_indices[i, rank].item()
                    confidence = top_probs[i, rank].item()
                    records.append({
                        "image_idx": image_idx,
                        "true_species": species_names[true_label],
                        "rank": rank + 1,
                        "pred_species": species_names[pred_label],
                        "confidence": confidence,
                        "confidence_gain": confidence - baseline_prob,
                        "is_correct": int(pred_label == true_label),
                    })
                image_idx += 1

    computed_metrics = generate_experiment_reports(
        records_df=pd.DataFrame(records),
        all_y_true=all_y_true,
        all_y_pred=all_y_pred,
        species_names=species_names,
        train_real=train_real,
        output_dir=output_dir,
        all_y_probs=all_y_probs,
        model_title=f"{model_name.upper()} Latent Prototype",
        gain_threshold=GAIN_THRESHOLD
    )

    tracker = SpidexTracker(experiment_name=exp_name)
    tracker.log_experiment(
        run_name=run_name,
        hyperparameters={
            "backbone": model_name,
            "input_size": input_size,
            "temperature": TEMPERATURE,
            "feature_dim": feature_dim
        },
        metrics=computed_metrics,
        species_names=species_names,
        train_samples=train_samples,
        val_real=val_real,
        test_real=test_real,
        output_dir=output_dir,
        head_module=None
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="dinov2", choices=["all", "dinov2", "openclip", "convnext", "convnextv2", "swin", "regnet"])
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--exp_name", type=str, default="01_Latent_Prototypes")
    args = parser.parse_args()

    targets = ["dinov2", "openclip", "convnext", "swin", "regnet"] if args.model == "all" else [args.model]
    for target in targets:
        run_latent_experiment(target, input_size=args.input_size, exp_name=args.exp_name)

if __name__ == "__main__":
    main()