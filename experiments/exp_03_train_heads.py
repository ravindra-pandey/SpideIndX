"""
This experiment benchmarks specialized classification heads on frozen backbone features.
It supports training and comparing three different probing strategies:
1. Habitus Fusion Head
2. Cosine Prototype Head: Learns spherical class prototypes using scaled cosine metric learning.
3. Multi-Sample Dropout Probe: Averages predictions across multiple parallel dropout masks
   to produce more robust decision boundaries on limited training data.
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
from utils.epoch_log import EpochMetricLogger, build_epoch_row, learning_rates, score_loader
from utils.metrics import generate_experiment_reports
from utils.tracker import SpidexTracker
from models.backbones import get_backbone
from models.heads import HabitusFusionHead, CosinePrototypeHead, MultiDropoutProbe

ImageFile.LOAD_TRUNCATED_IMAGES = True
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

def extract_cached_features(extract_fn, dataset, batch_size=16):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    feats_list, labels_list = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            feats = extract_fn(imgs.to(DEVICE))
            feats_list.append(feats.cpu())
            labels_list.append(lbls)
    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=["dinov2", "openclip", "convnext", "convnextv2", "swin", "regnet"])
    parser.add_argument("--head", type=str, default="habitus", choices=["habitus", "cosine", "multidropout"], help="Select the classification head to train.")
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--exp_name", type=str, default="02_Supervised_Head_Probing")
    args = parser.parse_args()

    model_name = args.model.lower()
    
    train_samples, val_real, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    extract_fn, eval_transform, feature_dim = get_backbone(model_name, input_size=args.input_size, device=DEVICE)

    if args.head == "habitus":
        head = HabitusFusionHead(in_features=feature_dim, num_classes=num_classes, dropout_p=args.dropout).to(DEVICE)
    elif args.head == "cosine":
        head = CosinePrototypeHead(in_features=feature_dim, num_classes=num_classes).to(DEVICE)
    elif args.head == "multidropout":
        head = MultiDropoutProbe(in_features=feature_dim, num_classes=num_classes, drop_p=args.dropout).to(DEVICE)

    head_class_name = head.__class__.__name__
    if args.head == "cosine":
        run_name = f"probe_{model_name}_{head_class_name}_size{args.input_size}"
    else:
        run_name = f"probe_{model_name}_{head_class_name}_drop{args.dropout}_size{args.input_size}"

    output_dir = os.path.join(REPORTS_ROOT, run_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n=======================================================")
    print(f"Experiment: {args.exp_name}")
    print(f"Run: {run_name}")
    print(f"Head Type: {head_class_name}")
    print(f"=======================================================")

    print(f"Extracting frozen latent features for {model_name.upper()}...")
    X_train, y_train = extract_cached_features(extract_fn, DorsalSpiderDataset(train_samples, transform=eval_transform), batch_size=args.batch_size)
    X_val, y_val = extract_cached_features(extract_fn, DorsalSpiderDataset(val_real, transform=eval_transform), batch_size=args.batch_size)
    X_test, y_test = extract_cached_features(extract_fn, DorsalSpiderDataset(test_real, transform=eval_transform), batch_size=args.batch_size)

    class_counts = Counter(y_train.tolist())
    sample_weights = [1.0 / math.sqrt(class_counts[label.item()]) for label in y_train]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, sampler=sampler)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=args.batch_size, shuffle=False)
    train_eval_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=False)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    best_loss = float("inf")
    save_path = os.path.join(output_dir, "best_head.pth")
    epoch_logger = EpochMetricLogger(output_dir)

    def forward_eval(batch):
        feats, labels = batch
        return head(feats.to(DEVICE)), labels

    print(f"\n--- Training {head_class_name} ---")
    for epoch in range(args.epochs):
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

        avg_val_loss = val_loss / val_total

        lr, _ = learning_rates(optimizer)
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(head.state_dict(), save_path)

        train_scores = score_loader(forward_eval, train_eval_loader, DEVICE)
        val_scores = score_loader(forward_eval, val_loader, DEVICE)
        epoch_logger.log(build_epoch_row(
            epoch, avg_train_loss, avg_val_loss, train_scores, val_scores, lr
        ))

        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            print(f"Epoch [{epoch+1:02d}/{args.epochs}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    head.load_state_dict(torch.load(save_path))
    head.eval()

    all_y_true, all_y_pred, all_y_probs, records = [], [], [], []
    image_idx = 0
    
    with torch.no_grad():
        for feats, labels in test_loader:
            feats = feats.to(DEVICE)
            probs = torch.softmax(head(feats), dim=1)
            top_probs, top_indices = torch.topk(probs, k=min(5, num_classes), dim=1)
            predicted = probs.argmax(dim=1)

            all_y_true.extend(labels.tolist())
            all_y_pred.extend(predicted.cpu().tolist())
            all_y_probs.extend(probs.cpu().numpy().tolist())

            for i in range(feats.size(0)):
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

    computed_metrics = generate_experiment_reports(
        records_df=pd.DataFrame(records),
        all_y_true=all_y_true,
        all_y_pred=all_y_pred,
        species_names=species_names,
        train_real=train_real,
        output_dir=output_dir,
        all_y_probs=all_y_probs,
        model_title=f"{model_name.upper()} {head_class_name}",
        gain_threshold=GAIN_THRESHOLD
    )
    computed_metrics["best_val_loss"] = float(best_loss)

    tracker = SpidexTracker(experiment_name=args.exp_name)
    tracker.log_experiment(
        run_name=run_name,
        hyperparameters={
            "backbone": model_name,
            "head_type": head_class_name,
            "dropout": args.dropout if args.head != "cosine" else 0.0,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
            "input_size": args.input_size
        },
        metrics=computed_metrics,
        species_names=species_names,
        train_samples=train_samples,
        val_real=val_real,
        test_real=test_real, 
        output_dir=output_dir,
        head_module=head,
        epoch_metrics=epoch_logger.as_series()
    )

if __name__ == "__main__":
    main()