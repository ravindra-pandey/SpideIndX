
"""
This experiment evaluates a hybrid multi-paradigm ensemble feature projection.
Stream 1 trains a Habitus Fusion head on frozen DINOv2 features to learn specialized dorsal
spider representations,
while Stream 2 uses frozen OpenCLIP embeddings to compute prototypes (mean of embeddings per class).

Alpha is chosen on the real validation photos. The reported score uses that alpha on the real test photos.
"""


import math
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
from utils.epoch_log import (
    EpochMetricLogger,
    build_epoch_row,
    classification_scores,
    learning_rates,
    score_loader,
    write_alpha_sweep,
)
from utils.metrics import generate_experiment_reports
from utils.tracker import SpidexTracker
from models.backbones import get_backbone
from models.heads import HabitusFusionHead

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
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--exp_name", type=str, default="03_Multi_Paradigm_Ensembles")
    args = parser.parse_args()

    temp_output_dir = os.path.join(REPORTS_ROOT, "temp_ensemble_habitus_clip")
    os.makedirs(temp_output_dir, exist_ok=True)

    print(f"\n=======================================================")
    print(f"Experiment: {args.exp_name}")
    print(f"Running Ensemble: DINOv2 (Habitus) + OpenCLIP (Centroids) [Size: {args.input_size}]")
    print(f"=======================================================")

    train_samples, val_real, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    print("\n[1/3] Extracting DINOv2 & Training Habitus Head...")
    dino_extract, dino_tf, dino_dim = get_backbone("dinov2", input_size=args.input_size, device=DEVICE)
    X_train_dino, y_train_dino = extract_features(dino_extract, DorsalSpiderDataset(train_samples, transform=dino_tf), batch_size=args.batch_size)
    X_val_dino, y_val_dino = extract_features(dino_extract, DorsalSpiderDataset(val_real, transform=dino_tf), batch_size=args.batch_size)
    X_test_dino, y_test_dino = extract_features(dino_extract, DorsalSpiderDataset(test_real, transform=dino_tf), batch_size=args.batch_size)
    del dino_extract
    torch.cuda.empty_cache()

    class_counts = Counter(y_train_dino.tolist())
    sample_weights = [1.0 / math.sqrt(class_counts[label.item()]) for label in y_train_dino]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    dino_loader = DataLoader(TensorDataset(X_train_dino, y_train_dino), batch_size=args.batch_size, sampler=sampler)
    dino_val_loader = DataLoader(TensorDataset(X_val_dino, y_val_dino), batch_size=args.batch_size, shuffle=False)
    dino_train_eval_loader = DataLoader(TensorDataset(X_train_dino, y_train_dino), batch_size=args.batch_size, shuffle=False)

    habitus_head = HabitusFusionHead(in_features=dino_dim, num_classes=num_classes, dropout_p=args.dropout).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = torch.optim.AdamW(habitus_head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    best_loss = float("inf")
    best_head_path = os.path.join(temp_output_dir, "best_dino_habitus.pth")
    epoch_logger = EpochMetricLogger(temp_output_dir)

    def forward_eval(batch):
        feats, labels = batch
        return habitus_head(feats.to(DEVICE)), labels

    for epoch in range(args.epochs):
        habitus_head.train()
        train_loss = 0.0
        for feats, labels in dino_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            if feats.size(0) < 2:
                continue
            optimizer.zero_grad()
            logits = habitus_head(feats)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * feats.size(0)

        avg_train_loss = train_loss / len(X_train_dino)

        habitus_head.eval()
        val_loss, val_total = 0.0, 0
        with torch.no_grad():
            for feats, labels in dino_val_loader:
                feats, labels = feats.to(DEVICE), labels.to(DEVICE)
                logits = habitus_head(feats)
                val_loss += criterion(logits, labels).item() * feats.size(0)
                val_total += labels.size(0)

        val_loss /= val_total
        lr, _ = learning_rates(optimizer)
        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(habitus_head.state_dict(), best_head_path)

        train_scores = score_loader(forward_eval, dino_train_eval_loader, DEVICE)
        val_scores = score_loader(forward_eval, dino_val_loader, DEVICE)
        epoch_logger.log(build_epoch_row(
            epoch, avg_train_loss, val_loss, train_scores, val_scores, lr
        ))

    habitus_head.load_state_dict(torch.load(best_head_path))
    habitus_head.eval()
    with torch.no_grad():
        dino_val_probs = torch.softmax(habitus_head(X_val_dino.to(DEVICE)), dim=1).cpu()
        dino_test_probs = torch.softmax(habitus_head(X_test_dino.to(DEVICE)), dim=1).cpu()

    print("\n[2/3] Extracting OpenCLIP & Computing Prototypes...")
    clip_extract, clip_tf, clip_dim = get_backbone("openclip", input_size=args.input_size, device=DEVICE)
    X_train_clip, y_train_clip = extract_features(clip_extract, DorsalSpiderDataset(train_samples, transform=clip_tf), batch_size=args.batch_size)
    X_val_clip, _ = extract_features(clip_extract, DorsalSpiderDataset(val_real, transform=clip_tf), batch_size=args.batch_size)
    X_test_clip, _ = extract_features(clip_extract, DorsalSpiderDataset(test_real, transform=clip_tf), batch_size=args.batch_size)
    del clip_extract
    torch.cuda.empty_cache()

    class_prototypes = {i: [] for i in range(num_classes)}
    for feat, label in zip(X_train_clip, y_train_clip):
        class_prototypes[label.item()].append(feat)

    proto_matrix = torch.stack([
        torch.stack(class_prototypes[c]).mean(dim=0) if len(class_prototypes[c]) > 0 else torch.zeros(clip_dim)
        for c in range(num_classes)
    ])
    proto_matrix = proto_matrix / proto_matrix.norm(p=2, dim=-1, keepdim=True)

    with torch.no_grad():
        clip_val_probs = torch.softmax(torch.mm(X_val_clip, proto_matrix.T) / TEMPERATURE, dim=1).cpu()
        clip_test_probs = torch.softmax(torch.mm(X_test_clip, proto_matrix.T) / TEMPERATURE, dim=1).cpu()

    print("\n[3/3] Evaluating Alpha Blending Ratios on validation...")
    y_val_np = y_val_dino.numpy()
    best_acc, best_alpha = -1.0, 0.5
    sweep_rows = []

    for a in np.linspace(0.0, 1.0, 21):
        blended = a * dino_val_probs + (1.0 - a) * clip_val_probs
        scores = classification_scores(y_val_np, blended.argmax(dim=1).numpy())
        acc = scores["accuracy"]
        sweep_rows.append({"alpha": float(a), "accuracy": acc, "macro_f1": scores["macro_f1"]})
        if acc > best_acc:
            best_acc = acc
            best_alpha = a

    blend_metrics = write_alpha_sweep(temp_output_dir, sweep_rows)

    run_name = f"ensemble_dinov2_habitus_openclip_latent_alpha{best_alpha:.2f}_size{args.input_size}"
    final_output_dir = os.path.join(REPORTS_ROOT, run_name)
    if os.path.exists(final_output_dir):
        import shutil
        shutil.rmtree(final_output_dir)
    os.rename(temp_output_dir, final_output_dir)

    final_probs = best_alpha * dino_test_probs + (1.0 - best_alpha) * clip_test_probs
    all_y_pred = final_probs.argmax(dim=1).tolist()
    all_y_true = y_test_dino.numpy().tolist()
    all_y_probs = final_probs.numpy().tolist()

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
        output_dir=final_output_dir,
        all_y_probs=all_y_probs,
        model_title=f"Ensemble Habitus + OpenCLIP [Alpha={best_alpha:.2f}]",
        gain_threshold=GAIN_THRESHOLD
    )
    computed_metrics["val_selection_accuracy"] = float(best_acc)

    tracker = SpidexTracker(experiment_name=args.exp_name)
    tracker.log_experiment(
        run_name=run_name,
        hyperparameters={
            "stream_1": "dinov2_habitus_fusion_head",
            "stream_2": "openclip_latent_prototype_centroids",
            "optimal_alpha": float(best_alpha),
            "temperature": TEMPERATURE,
            "input_size": args.input_size,
            "epochs": args.epochs,
            "lr": args.lr
        },
        metrics=computed_metrics,
        species_names=species_names,
        train_samples=train_samples,
        val_real=val_real,
        test_real=test_real, 
        output_dir=final_output_dir,
        head_module=habitus_head,
        epoch_metrics={**epoch_logger.as_series(), **blend_metrics}
    )

if __name__ == "__main__":
    main()