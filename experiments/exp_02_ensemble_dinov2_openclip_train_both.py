"""
This experiment creates a dual-trained late-fusion ensemble.
It independently trains two separate Two-Layer MLP classifiers: one on frozen DINOv2 features
and the other on frozen OpenCLIP features. Alpha is chosen on the real validation photos. The reported score uses that frozen
alpha on the real test photos. Training rows are the real training photos plus their augmentations.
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

from config.settings import BASE_PATH, REPORTS_ROOT, SEED, GAIN_THRESHOLD, DEVICE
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
from models.heads import TwoLayerMLPHead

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

def train_mlp_stream(model_name, X_train, y_train, X_val, y_val, num_classes, hidden_dim, dropout_p, lr, weight_decay, epochs, batch_size, output_dir):
    print(f"\n--- Training Two-Layer MLP Head for {model_name.upper()} ---")
    in_features = X_train.size(1)
    head = TwoLayerMLPHead(in_features, num_classes, hidden_dim=hidden_dim, dropout_p=dropout_p).to(DEVICE)
    
    class_counts = Counter(y_train.tolist())
    sample_weights = [1.0 / math.sqrt(class_counts[label.item()]) for label in y_train]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, sampler=sampler)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    train_eval_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=False)
    
    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)
    
    best_loss = float("inf")
    best_weights_path = os.path.join(output_dir, f"best_{model_name}_mlp.pth")
    epoch_logger = EpochMetricLogger(output_dir, filename=f"epoch_metrics_{model_name}.csv")

    def forward_eval(batch):
        feats, labels = batch
        return head(feats.to(DEVICE)), labels
    
    for epoch in range(epochs):
        head.train()
        train_loss = 0.0
        for feats, labels in train_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            if feats.size(0) < 2:
                continue
            optimizer.zero_grad()
            logits = head(feats)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * feats.size(0)

        avg_train_loss = train_loss / len(X_train)
            
        head.eval()
        val_loss, val_total = 0.0, 0
        with torch.no_grad():
            for feats, labels in val_loader:
                feats, labels = feats.to(DEVICE), labels.to(DEVICE)
                logits = head(feats)
                val_loss += criterion(logits, labels).item() * feats.size(0)
                val_total += labels.size(0)
                
        val_loss /= val_total
        current_lr, _ = learning_rates(optimizer)
        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(head.state_dict(), best_weights_path)

        train_scores = score_loader(forward_eval, train_eval_loader, DEVICE)
        val_scores = score_loader(forward_eval, val_loader, DEVICE)
        epoch_logger.log(build_epoch_row(
            epoch, avg_train_loss, val_loss, train_scores, val_scores, current_lr
        ))
            
    head.load_state_dict(torch.load(best_weights_path))
    head.eval()
    return head, epoch_logger.as_series(prefix=f"{model_name}_")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--exp_name", type=str, default="03_Multi_Paradigm_Ensembles")
    args = parser.parse_args()

    temp_output_dir = os.path.join(REPORTS_ROOT, "temp_ensemble_dual_mlp")
    os.makedirs(temp_output_dir, exist_ok=True)

    print(f"\n=======================================================")
    print(f"Experiment: {args.exp_name}")
    print(f"Dual MLP Ensemble: DINOv2 (Trained MLP) + OpenCLIP (Trained MLP) [Size: {args.input_size}]")
    print(f"=======================================================")

    train_samples, val_real, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    print("\n[1/4] Extracting DINOv2 representations...")
    dino_extract, dino_tf, _ = get_backbone("dinov2", input_size=args.input_size, device=DEVICE)
    X_train_dino, y_train_dino = extract_features(dino_extract, DorsalSpiderDataset(train_samples, transform=dino_tf), batch_size=args.batch_size)
    X_val_dino, y_val_dino = extract_features(dino_extract, DorsalSpiderDataset(val_real, transform=dino_tf), batch_size=args.batch_size)
    X_test_dino, y_test_dino = extract_features(dino_extract, DorsalSpiderDataset(test_real, transform=dino_tf), batch_size=args.batch_size)
    del dino_extract
    torch.cuda.empty_cache()

    print("\n[2/4] Extracting OpenCLIP representations...")
    clip_extract, clip_tf, _ = get_backbone("openclip", input_size=args.input_size, device=DEVICE)
    X_train_clip, y_train_clip = extract_features(clip_extract, DorsalSpiderDataset(train_samples, transform=clip_tf), batch_size=args.batch_size)
    X_val_clip, y_val_clip = extract_features(clip_extract, DorsalSpiderDataset(val_real, transform=clip_tf), batch_size=args.batch_size)
    X_test_clip, y_test_clip = extract_features(clip_extract, DorsalSpiderDataset(test_real, transform=clip_tf), batch_size=args.batch_size)
    del clip_extract
    torch.cuda.empty_cache()

    print("\n[3/4] Training individual MLP heads...")
    dino_head, dino_epoch_metrics = train_mlp_stream(
        "dinov2", X_train_dino, y_train_dino, X_val_dino, y_val_dino, num_classes,
        args.hidden_dim, args.dropout, args.lr, args.weight_decay, args.epochs, args.batch_size, temp_output_dir
    )
    clip_head, clip_epoch_metrics = train_mlp_stream(
        "openclip", X_train_clip, y_train_clip, X_val_clip, y_val_clip, num_classes,
        args.hidden_dim, args.dropout, args.lr, args.weight_decay, args.epochs, args.batch_size, temp_output_dir
    )

    print("\n[4/4] Sweeping Ensemble Weights (Alpha) on validation...")
    with torch.no_grad():
        dino_val_probs = torch.softmax(dino_head(X_val_dino.to(DEVICE)), dim=1).cpu()
        clip_val_probs = torch.softmax(clip_head(X_val_clip.to(DEVICE)), dim=1).cpu()
        dino_probs = torch.softmax(dino_head(X_test_dino.to(DEVICE)), dim=1).cpu()
        clip_probs = torch.softmax(clip_head(X_test_clip.to(DEVICE)), dim=1).cpu()
    dino_acc = float((dino_probs.argmax(dim=1).numpy() == y_test_dino.numpy()).mean())
    clip_acc = float((clip_probs.argmax(dim=1).numpy() == y_test_clip.numpy()).mean())

    y_val_np = y_val_dino.numpy()
    best_acc, best_alpha = -1.0, 0.5
    sweep_rows = []

    for a in np.linspace(0.0, 1.0, 11):
        blended = a * dino_val_probs + (1.0 - a) * clip_val_probs
        scores = classification_scores(y_val_np, blended.argmax(dim=1).numpy())
        acc = scores["accuracy"]
        sweep_rows.append({"alpha": float(a), "accuracy": acc, "macro_f1": scores["macro_f1"]})
        if acc > best_acc:
            best_acc = acc
            best_alpha = a

    blend_metrics = write_alpha_sweep(temp_output_dir, sweep_rows)

    run_name = f"ensemble_dinov2_mlp_openclip_mlp_alpha{best_alpha:.2f}_size{args.input_size}"
    final_output_dir = os.path.join(REPORTS_ROOT, run_name)
    if os.path.exists(final_output_dir):
        import shutil
        shutil.rmtree(final_output_dir)
    os.rename(temp_output_dir, final_output_dir)

    final_probs = best_alpha * dino_probs + (1.0 - best_alpha) * clip_probs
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
        model_title=f"Ensemble Dual MLP (Alpha={best_alpha:.2f})",
        gain_threshold=GAIN_THRESHOLD
    )
    computed_metrics.update({
        "stream1_standalone_acc": float(dino_acc),
        "stream2_standalone_acc": float(clip_acc),
        "val_selection_accuracy": float(best_acc),
        "ensemble_accuracy_lift": float(computed_metrics["test_accuracy"] - max(dino_acc, clip_acc))
    })

    tracker = SpidexTracker(experiment_name=args.exp_name)
    tracker.log_experiment(
        run_name=run_name,
        hyperparameters={
            "stream1_model": "dinov2_vitl14",
            "stream2_model": "openclip_vith14",
            "head_type": "TwoLayerMLPHead",
            "hidden_dim": args.hidden_dim,
            "dropout": args.dropout,
            "optimal_alpha": float(best_alpha),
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
        head_module=dino_head,
        epoch_metrics={**dino_epoch_metrics, **clip_epoch_metrics, **blend_metrics}
    )

if __name__ == "__main__":
    main()