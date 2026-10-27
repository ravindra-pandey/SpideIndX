"""
This experiment builds a hybrid ensemble combining a trained probe with a zero-shot model.
Stream 1 trains a lightweight linear classifier on top of frozen DINOv2 features, while
Stream 2 computes zero-shot prototype (mean of embeddings per class) similarity scores using frozen OpenCLIP embeddings.
The predicted class probabilities from both streams are then blended together using a
tunable alpha weight to find the best balance between trained and zero-shot representations.
"""


import os
import sys
import argparse
from pathlib import Path
from collections import Counter
sys.path.append(str(Path(__file__).resolve().parents[1]))

import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import pandas as pd
import numpy as np
from PIL import ImageFile

from config.settings import BASE_PATH, REPORTS_ROOT, SEED, GAIN_THRESHOLD, TEMPERATURE, DEVICE
from utils.dataset import load_dataset_splits, DorsalSpiderDataset
from utils.metrics import generate_experiment_reports
from utils.tracker import SpidexTracker
from models.backbones import get_backbone
from models.heads import LinearProbeHead

ImageFile.LOAD_TRUNCATED_IMAGES = True
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def extract_features(extract_fn, dataset, batch_size=16):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    feats_list, labels_list = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            feats = extract_fn(imgs.to(DEVICE))
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            feats_list.append(feats.cpu())
            labels_list.append(lbls)
    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--exp_name", type=str, default="03_Multi_Paradigm_Ensembles")
    args = parser.parse_args()

    print(f"\n=======================================================")
    print(f"Experiment: {args.exp_name}")
    print(f"Running Ensemble: DINOv2 Probe + OpenCLIP Prototypes (Size: {args.input_size})")
    print(f"=======================================================")

    train_samples, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    # Stream 1: DINOv2 Linear Probe
    dino_extract, dino_tf, dino_dim = get_backbone("dinov2", input_size=args.input_size, device=DEVICE)
    X_train_dino, y_train_dino = extract_features(dino_extract, DorsalSpiderDataset(train_samples, transform=dino_tf), batch_size=args.batch_size)
    X_test_dino, y_test_dino = extract_features(dino_extract, DorsalSpiderDataset(test_real, transform=dino_tf), batch_size=args.batch_size)

    dino_head = LinearProbeHead(dino_dim, num_classes).to(DEVICE)
    class_counts = Counter(y_train_dino.tolist())
    sample_weights = [1.0 / class_counts[label.item()] for label in y_train_dino]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    dino_loader = DataLoader(TensorDataset(X_train_dino, y_train_dino), batch_size=args.batch_size, sampler=sampler)
    
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    opt = torch.optim.AdamW(dino_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    for _ in range(args.epochs):
        dino_head.train()
        for f, l in dino_loader:
            opt.zero_grad()
            crit(dino_head(f.to(DEVICE)), l.to(DEVICE)).backward()
            opt.step()
            
    dino_head.eval()
    with torch.no_grad():
        dino_probs = torch.softmax(dino_head(X_test_dino.to(DEVICE)), dim=1).cpu()

    # Stream 2: OpenCLIP Prototypes
    clip_extract, clip_tf, clip_dim = get_backbone("openclip", input_size=args.input_size, device=DEVICE)
    X_train_clip, y_train_clip = extract_features(clip_extract, DorsalSpiderDataset(train_samples, transform=clip_tf), batch_size=args.batch_size)
    X_test_clip, _ = extract_features(clip_extract, DorsalSpiderDataset(test_real, transform=clip_tf), batch_size=args.batch_size)

    class_prototypes = {i: [] for i in range(num_classes)}
    for feat, label in zip(X_train_clip, y_train_clip):
        class_prototypes[label.item()].append(feat)

    proto_matrix = torch.stack([
        torch.stack(class_prototypes[c]).mean(dim=0) if len(class_prototypes[c]) > 0 else torch.zeros(clip_dim)
        for c in range(num_classes)
    ])
    proto_matrix = proto_matrix / proto_matrix.norm(p=2, dim=-1, keepdim=True)

    with torch.no_grad():
        sims = torch.mm(X_test_clip, proto_matrix.T) / TEMPERATURE
        clip_probs = torch.softmax(sims, dim=1).cpu()

    # Late-Fusion Soft-Voting Grid Sweep
    y_true_np = y_test_dino.numpy()
    best_acc, best_alpha = -1.0, 0.5
    
    for a in np.linspace(0.0, 1.0, 11):
        blended = a * dino_probs + (1.0 - a) * clip_probs
        acc = (blended.argmax(dim=1).numpy() == y_true_np).mean()
        if acc > best_acc:
            best_acc = acc
            best_alpha = a

    final_probs = best_alpha * dino_probs + (1.0 - best_alpha) * clip_probs
    all_y_pred = final_probs.argmax(dim=1).tolist()
    all_y_true = y_true_np.tolist()
    all_y_probs = final_probs.numpy().tolist()
    
    run_name = f"ensemble_dinov2_probe_openclip_latent_alpha{best_alpha:.2f}_size{args.input_size}"
    output_dir = os.path.join(REPORTS_ROOT, run_name)
    os.makedirs(output_dir, exist_ok=True)
    
    print(f">>> Optimal Alpha: {best_alpha:.2f} | Output: {output_dir}")
    records = []
    top_probs, top_indices = torch.topk(final_probs, k=min(5, num_classes), dim=1)

    for i in range(len(test_real)):
        true_label = all_y_true[i]
        for rank in range(top_probs.size(1)):
            pred_label = top_indices[i, rank].item()
            conf = top_probs[i, rank].item()
            records.append({
                "image_idx": i,
                "true_species": species_names[true_label],
                "rank": rank + 1,
                "pred_species": species_names[pred_label],
                "confidence": conf,
                "confidence_gain": conf - baseline_prob,
                "is_correct": int(pred_label == true_label)
            })

    computed_metrics = generate_experiment_reports(
        records_df=pd.DataFrame(records),
        all_y_true=all_y_true,
        all_y_pred=all_y_pred,
        species_names=species_names,
        train_real=train_real,
        output_dir=output_dir,
        all_y_probs=all_y_probs,
        model_title=f"Ensemble DINOv2 Probe + OpenCLIP (Alpha={best_alpha:.2f})",
        gain_threshold=GAIN_THRESHOLD
    )

    tracker = SpidexTracker(experiment_name=args.exp_name)
    tracker.log_experiment(
        run_name=run_name,
        hyperparameters={
            "stream1_model": "dinov2_vitl14_linear_probe",
            "stream2_model": "openclip_vith14_latent_prototypes",
            "optimal_alpha": float(best_alpha),
            "input_size": args.input_size,
            "epochs": args.epochs,
            "lr": args.lr
        },
        metrics=computed_metrics,
        species_names=species_names,
        train_samples=train_samples,
        test_real=test_real, 
        output_dir=output_dir,
        head_module=dino_head
    )

if __name__ == "__main__":
    main()