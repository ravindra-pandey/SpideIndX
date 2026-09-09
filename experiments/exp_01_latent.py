# experiments/exp_run_latent.py
import os
import sys
import argparse
from pathlib import Path

# Ensure root (Spidex/) is discoverable regardless of working directory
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


def run_latent_experiment(model_name: str, input_size: int = 224):
    exp_name = f"exp_zeroshot_{model_name}_size{input_size}"
    output_dir = os.path.join(REPORTS_ROOT, exp_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n=======================================================")
    print(f"Running Zero-Shot Latent Experiment: {model_name.upper()}")
    print(f"Input Resolution: {input_size}x{input_size}")
    print(f"Output Directory: {output_dir}")
    print(f"=======================================================")

    # 1. Dataset splits
    train_samples, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    # 2. Backbone extractor & transforms
    extract_fn, eval_transform, feature_dim = get_backbone(model_name, input_size=input_size, device=DEVICE)

    train_loader = DataLoader(
        DorsalSpiderDataset(train_samples, transform=eval_transform),
        batch_size=16,
        shuffle=False,
        num_workers=2
    )
    test_loader = DataLoader(
        DorsalSpiderDataset(test_real, transform=eval_transform),
        batch_size=16,
        shuffle=False,
        num_workers=2
    )

    # 3. Compute Prototype Centroids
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

    # Save prototype tensor locally
    torch.save(
        {
            "proto_matrix": proto_matrix.cpu(),
            "species_names": species_names,
            "class_to_idx": class_to_idx,
        },
        os.path.join(output_dir, "class_prototypes.pt")
    )

    # 4. Temperature-Scaled Cosine Similarity Inference
    print("Running similarity inference on test set...", flush=True)
    all_y_true, all_y_pred, records = [], [], []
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

    # 5. Generate and export the 5 standard analytical reports
    generate_experiment_reports(
        records_df=pd.DataFrame(records),
        all_y_true=all_y_true,
        all_y_pred=all_y_pred,
        species_names=species_names,
        train_real=train_real,
        output_dir=output_dir,
        model_title=f"{model_name.upper()} Latent Prototype Similarity",
        gain_threshold=GAIN_THRESHOLD
    )

    # 6. Central MLflow & Local Metadata Logging
    acc = (np.array(all_y_true) == np.array(all_y_pred)).mean()
    tracker = SpidexTracker()
    tracker.log_experiment(
        experiment_name=exp_name,
        hyperparameters={
            "model": model_name,
            "paradigm": "zero_shot_latent_prototypes",
            "input_size": input_size,
            "temperature": TEMPERATURE,
            "feature_dim": feature_dim
        },
        metrics={
            "test_accuracy": float(acc),
            "test_samples": len(test_real),
            "train_samples": len(train_samples)
        },
        species_names=species_names,
        train_samples=train_samples,
        test_real=test_real,
        output_dir=output_dir,
        head_module=None
    )


def main():
    parser = argparse.ArgumentParser(description="Run zero-shot latent prototype matching for foundation backbones.")
    parser.add_argument(
        "--model",
        type=str,
        default="dinov2",
        choices=["all", "dinov2", "openclip", "convnext", "swin", "regnet"],
        help="Model backbone to run or 'all' to run sequentially."
    )
    parser.add_argument(
        "--input_size",
        type=int,
        default=224,
        help="Input image resolution (default: 224)."
    )
    args = parser.parse_args()

    targets = ["dinov2", "openclip", "convnext", "swin", "regnet"] if args.model == "all" else [args.model]
    for target in targets:
        run_latent_experiment(target, input_size=args.input_size)


if __name__ == "__main__":
    main()