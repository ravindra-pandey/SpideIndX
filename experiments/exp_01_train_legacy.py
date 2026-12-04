"""
This experiment evaluates the legacy baseline model architecture.
It uses a pre-trained ResNet-50 backbone connected to a Habitus Fusion classification
head. The network is trained with class-weighted sampling and cross-entropy loss to
classify dorsal spider images, serving as a historical baseline to measure performance
improvements introduced by modern foundation models like DINOv2 and OpenCLIP.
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
import numpy as np
import pandas as pd
from PIL import ImageFile
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.models import ResNet50_Weights

from config.settings import BASE_PATH, REPORTS_ROOT, SEED, GAIN_THRESHOLD, DEVICE
from utils.dataset import load_dataset_splits, DorsalSpiderDataset, ResizeWithPadding
from utils.epoch_log import EpochMetricLogger, build_epoch_row, learning_rates, score_loader
from utils.metrics import generate_experiment_reports
from utils.tracker import SpidexTracker
from models.heads import HabitusFusionHead

ImageFile.LOAD_TRUNCATED_IMAGES = True
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

class LegacyHabitusModel(nn.Module):
    def __init__(self, num_classes: int, dropout_p: float = 0.0):
        super().__init__()
        backbone = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.encoder = backbone
        self.head = HabitusFusionHead(in_features=feature_dim, num_classes=num_classes, dropout_p=dropout_p)

    def forward(self, x):
        features = self.encoder(x)
        return self.head(features)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dropout", type=float, default=0.0, help="0.0 for T2, 0.3 for T3")
    parser.add_argument("--input_size", type=int, default=518)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--exp_name", type=str, default="02_Supervised_Head_Probing")
    args = parser.parse_args()

    run_name = f"probe_resnet50_HabitusFusionHead_drop{args.dropout}_size{args.input_size}"
    output_dir = os.path.join(REPORTS_ROOT, run_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n=======================================================")
    print(f"Experiment: {args.exp_name}")
    print(f"Run: {run_name}")
    print(f"=======================================================")

    train_samples, val_real, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    train_transform = transforms.Compose([
        ResizeWithPadding(size=args.input_size, fill=(255, 255, 255)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),                                               
        transforms.RandomRotation(25),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    test_transform = transforms.Compose([
        ResizeWithPadding(size=args.input_size, fill=(255, 255, 255)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = DorsalSpiderDataset(train_samples, transform=train_transform)
    val_dataset = DorsalSpiderDataset(val_real, transform=test_transform)
    test_dataset = DorsalSpiderDataset(test_real, transform=test_transform)

    class_counts = Counter([s["label"] for s in train_samples])
    sample_weights = [1.0 / math.sqrt(class_counts[s["label"]]) for s in train_samples]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=2, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    train_eval_loader = DataLoader(
        DorsalSpiderDataset(train_samples, transform=test_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
    )

    model = LegacyHabitusModel(num_classes=num_classes, dropout_p=args.dropout).to(DEVICE)
    for param in model.encoder.parameters():
        param.requires_grad = False
    for param in model.encoder.layer4.parameters():
        param.requires_grad = True

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.Adam([
        {"params": filter(lambda p: p.requires_grad, model.encoder.parameters()), "lr": 1e-5},
        {"params": model.head.parameters(), "lr": 1e-4}
    ], weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

    best_loss = float("inf")
    save_path = os.path.join(output_dir, "best_habitus_model.pth")
    epoch_logger = EpochMetricLogger(output_dir)

    def forward_eval(batch):
        images, labels = batch
        return model(images.to(DEVICE)), labels

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            
        avg_train_loss = train_loss / len(train_dataset)

        model.eval()
        val_loss, val_total = 0.0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                logits = model(images)
                val_loss += criterion(logits, labels).item() * images.size(0)
                val_total += labels.size(0)
                
            avg_val_loss = val_loss / val_total

        lr, lr_head = learning_rates(optimizer)
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)

        train_scores = score_loader(forward_eval, train_eval_loader, DEVICE)
        val_scores = score_loader(forward_eval, val_loader, DEVICE)
        epoch_logger.log(build_epoch_row(
            epoch, avg_train_loss, avg_val_loss, train_scores, val_scores, lr, lr_head
        ))

    model.load_state_dict(torch.load(save_path))
    model.eval()

    all_y_true, all_y_pred, all_y_probs, records = [], [], [], []
    image_idx = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            probs = torch.softmax(model(images), dim=1)
            top_probs, top_indices = torch.topk(probs, k=min(5, num_classes), dim=1)
            predicted = probs.argmax(dim=1)

            all_y_true.extend(labels.cpu().tolist())
            all_y_pred.extend(predicted.cpu().tolist())
            all_y_probs.extend(probs.cpu().numpy().tolist())

            for i in range(images.size(0)):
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
        model_title=f"Legacy ResNet50 (drop={args.dropout})",
        gain_threshold=GAIN_THRESHOLD
    )
    computed_metrics["best_val_loss"] = float(best_loss)

    tracker = SpidexTracker(experiment_name=args.exp_name)
    tracker.log_experiment(
        run_name=run_name,
        hyperparameters={"backbone": "resnet50", "dropout": args.dropout, "epochs": args.epochs, "input_size": args.input_size},
        metrics=computed_metrics,
        species_names=species_names,
        train_samples=train_samples,
        val_real=val_real,
        test_real=test_real, 
        output_dir=output_dir,
        head_module=model.head,
        epoch_metrics=epoch_logger.as_series()
    )

if __name__ == "__main__":
    main()