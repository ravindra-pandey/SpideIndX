"""
This experiment implements dual-stream multi-modal contour fusion.
For every spider image, an automated edge-detection pipeline extracts a clean black-and-white
outline (contour) showing the spider's physical body and leg shape. Both the original
RGB photo and the contour image are passed through the frozen backbone, and their features are
combined using one of three fusion strategies—concatenation, addition, or dynamic learned gating—
before being passed to an MLP classifier.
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
from torch.utils.data import Dataset, DataLoader, TensorDataset, WeightedRandomSampler
import pandas as pd
import numpy as np
from PIL import Image, ImageOps, ImageFile

from config.settings import BASE_PATH, REPORTS_ROOT, SEED, GAIN_THRESHOLD, DEVICE
from utils.dataset import load_dataset_splits
from utils.contour_extractor import extract_spider_contour
from utils.epoch_log import EpochMetricLogger, build_epoch_row, learning_rates, score_loader
from utils.metrics import generate_experiment_reports
from utils.tracker import SpidexTracker
from models.backbones import get_backbone

ImageFile.LOAD_TRUNCATED_IMAGES = True
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

class DualStreamSpiderDataset(Dataset):
    def __init__(self, samples, input_size: int = 518, transform=None):
        self.samples = samples
        self.input_size = input_size
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        raw_pil = Image.open(sample["path"])
        raw_pil = ImageOps.exif_transpose(raw_pil).convert("RGB")
        contour_pil = extract_spider_contour(
            raw_pil, target_size=self.input_size, pad_fill=(255, 255, 255), invert_contour=True
        )

        if self.transform:
            img_rgb = self.transform(raw_pil)
            img_contour = self.transform(contour_pil)
        else:
            img_rgb = raw_pil
            img_contour = contour_pil

        return img_rgb, img_contour, sample["label"]

class DualStreamFusionHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, fusion_mode: str = "concat", dropout_p: float = 0.3):
        super().__init__()
        self.fusion_mode = fusion_mode

        if fusion_mode == "concat":
            fused_dim = in_features * 2
            self.net = nn.Sequential(
                nn.Linear(fused_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(p=dropout_p),
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(p=dropout_p),
                nn.Linear(128, num_classes)
            )
        elif fusion_mode == "add":
            self.net = nn.Sequential(
                nn.Linear(in_features, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(p=dropout_p),
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(p=dropout_p),
                nn.Linear(128, num_classes)
            )
        elif fusion_mode == "gated":
            self.gate = nn.Sequential(nn.Linear(in_features * 2, in_features), nn.Sigmoid())
            self.net = nn.Sequential(
                nn.Linear(in_features, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(p=dropout_p),
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(p=dropout_p),
                nn.Linear(128, num_classes)
            )

    def forward(self, rgb_feats, contour_feats):
        f_rgb = rgb_feats / rgb_feats.norm(p=2, dim=-1, keepdim=True)
        f_cnt = contour_feats / contour_feats.norm(p=2, dim=-1, keepdim=True)

        if self.fusion_mode == "concat":
            fused = torch.cat([f_rgb, f_cnt], dim=1)
        elif self.fusion_mode == "add":
            fused = f_rgb + f_cnt
        elif self.fusion_mode == "gated":
            cat_feats = torch.cat([f_rgb, f_cnt], dim=1)
            g = self.gate(cat_feats)
            fused = g * f_rgb + (1.0 - g) * f_cnt

        return self.net(fused)

def extract_dual_stream_features(extract_fn, dataset, batch_size=16):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    rgb_list, cnt_list, labels_list = [], [], []
    with torch.no_grad():
        for imgs_rgb, imgs_cnt, lbls in loader:
            feats_rgb = extract_fn(imgs_rgb.to(DEVICE))
            feats_cnt = extract_fn(imgs_cnt.to(DEVICE))
            rgb_list.append(feats_rgb.cpu())
            cnt_list.append(feats_cnt.cpu())
            labels_list.append(lbls)
    return torch.cat(rgb_list, dim=0), torch.cat(cnt_list, dim=0), torch.cat(labels_list, dim=0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="dinov2", choices=["dinov2", "openclip", "convnext", "convnextv2", "swin", "regnet"])
    parser.add_argument("--fusion_mode", type=str, default="concat", choices=["concat", "add", "gated"])
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--exp_name", type=str, default="04_Multi_Modal_Contour_Fusion")
    args = parser.parse_args()

    model_name = args.model.lower()
    fusion_mode = args.fusion_mode.lower()
    
    run_name = f"fusion_{model_name}_{fusion_mode}_size{args.input_size}"
    output_dir = os.path.join(REPORTS_ROOT, run_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n=======================================================")
    print(f"Experiment: {args.exp_name}")
    print(f"Run: {run_name}")
    print(f"=======================================================")

    train_samples, val_real, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    extract_fn, eval_transform, feature_dim = get_backbone(model_name, input_size=args.input_size, device=DEVICE)

    print("Extracting RGB and Contour representations for training split...")
    train_dataset = DualStreamSpiderDataset(train_samples, input_size=args.input_size, transform=eval_transform)
    X_train_rgb, X_train_cnt, y_train = extract_dual_stream_features(extract_fn, train_dataset, batch_size=args.batch_size)

    print("Extracting RGB and Contour representations for validation split...")
    val_dataset = DualStreamSpiderDataset(val_real, input_size=args.input_size, transform=eval_transform)
    X_val_rgb, X_val_cnt, y_val = extract_dual_stream_features(extract_fn, val_dataset, batch_size=args.batch_size)

    print("Extracting RGB and Contour representations for testing split...")
    test_dataset = DualStreamSpiderDataset(test_real, input_size=args.input_size, transform=eval_transform)
    X_test_rgb, X_test_cnt, y_test = extract_dual_stream_features(extract_fn, test_dataset, batch_size=args.batch_size)
    del extract_fn
    torch.cuda.empty_cache()

    class_counts = Counter(y_train.tolist())
    sample_weights = [1.0 / math.sqrt(class_counts[label.item()]) for label in y_train]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(TensorDataset(X_train_rgb, X_train_cnt, y_train), batch_size=args.batch_size, sampler=sampler)
    val_loader = DataLoader(TensorDataset(X_val_rgb, X_val_cnt, y_val), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test_rgb, X_test_cnt, y_test), batch_size=args.batch_size, shuffle=False)
    train_eval_loader = DataLoader(TensorDataset(X_train_rgb, X_train_cnt, y_train), batch_size=args.batch_size, shuffle=False)

    head = DualStreamFusionHead(in_features=feature_dim, num_classes=num_classes, fusion_mode=fusion_mode, dropout_p=args.dropout).to(DEVICE)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.0)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    best_loss = float("inf")
    save_path = os.path.join(output_dir, f"best_{fusion_mode}_fusion_head.pth")
    epoch_logger = EpochMetricLogger(output_dir)

    def forward_eval(batch):
        f_rgb, f_cnt, labels = batch
        return head(f_rgb.to(DEVICE), f_cnt.to(DEVICE)), labels

    for epoch in range(args.epochs):
        head.train()
        train_loss = 0.0
        for f_rgb, f_cnt, labels in train_loader:
            f_rgb, f_cnt, labels = f_rgb.to(DEVICE), f_cnt.to(DEVICE), labels.to(DEVICE)
            if f_rgb.size(0) < 2:
                continue
            optimizer.zero_grad()
            logits = head(f_rgb, f_cnt)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * f_rgb.size(0)

        avg_train_loss = train_loss / len(y_train)

        head.eval()
        val_loss, val_total = 0.0, 0
        with torch.no_grad():
            for f_rgb, f_cnt, labels in val_loader:
                f_rgb, f_cnt, labels = f_rgb.to(DEVICE), f_cnt.to(DEVICE), labels.to(DEVICE)
                logits = head(f_rgb, f_cnt)
                val_loss += criterion(logits, labels).item() * f_rgb.size(0)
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

    head.load_state_dict(torch.load(save_path))
    head.eval()

    all_y_true, all_y_pred, all_y_probs, records = [], [], [], []
    image_idx = 0

    with torch.no_grad():
        for f_rgb, f_cnt, labels in test_loader:
            f_rgb, f_cnt = f_rgb.to(DEVICE), f_cnt.to(DEVICE)
            probs = torch.softmax(head(f_rgb, f_cnt), dim=1)
            top_probs, top_indices = torch.topk(probs, k=min(5, num_classes), dim=1)
            predicted = probs.argmax(dim=1)

            all_y_true.extend(labels.tolist())
            all_y_pred.extend(predicted.cpu().tolist())
            all_y_probs.extend(probs.cpu().numpy().tolist())

            for i in range(f_rgb.size(0)):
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
        model_title=f"{model_name.upper()} RGB+Contour ({fusion_mode.upper()})",
        gain_threshold=GAIN_THRESHOLD
    )
    computed_metrics["best_val_loss"] = float(best_loss)

    tracker = SpidexTracker(experiment_name=args.exp_name)
    tracker.log_experiment(
        run_name=run_name,
        hyperparameters={
            "backbone": model_name,
            "fusion_mode": fusion_mode,
            "head_type": "DualStreamFusionHead",
            "dropout": args.dropout,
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