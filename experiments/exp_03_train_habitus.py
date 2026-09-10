# experiments/02_trainable_heads/exp_train_habitus_mlp.py
import os
import sys
import argparse
from pathlib import Path
from collections import Counter

# Ensure project root (Spidex/) is in sys.path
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
from utils.metrics import generate_experiment_reports
from utils.tracker import SpidexTracker
from models.backbones import get_backbone
from models.heads import HabitusFusionMLPHead

ImageFile.LOAD_TRUNCATED_IMAGES = True

# --- MANUAL EXPERIMENT CONFIGURATION ---
INPUT_SIZE = 224
BATCH_SIZE = 16
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3
DROPOUT_RATE = 0.3

# Set seeds
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def extract_cached_features(extract_fn, dataset):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    feats_list, labels_list = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            feats = extract_fn(imgs.to(DEVICE))
            feats_list.append(feats.cpu())
            labels_list.append(lbls)
    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)


def main():
    # Only and only the base model is taken as a CLI argument
    parser = argparse.ArgumentParser(description="Train Habitus Fusion MLP on a selected backbone.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["dinov2", "openclip", "convnext", "swin", "regnet"],
        help="Base backbone model name"
    )
    args = parser.parse_args()

    model_name = args.model.lower()
    exp_name = f"exp_habitus_mlp_{model_name}_size{INPUT_SIZE}"
    output_dir = os.path.join(REPORTS_ROOT, exp_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n=======================================================")
    print(f"Base Backbone: {model_name.upper()}")
    print(f"Head: HabitusFusionMLPHead (Manual Architecture)")
    print(f"Output Directory: {output_dir}")
    print(f"=======================================================")

    # 1. Dataset splits
    train_samples, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    # 2. Extract frozen backbone latents
    extract_fn, eval_transform, feature_dim = get_backbone(model_name, input_size=INPUT_SIZE, device=DEVICE)

    print(f"Extracting frozen latent features for {model_name.upper()}...")
    X_train, y_train = extract_cached_features(extract_fn, DorsalSpiderDataset(train_samples, transform=eval_transform))
    X_test, y_test = extract_cached_features(extract_fn, DorsalSpiderDataset(test_real, transform=eval_transform))

    # 3. Balanced Sampler & DataLoaders
    class_counts = Counter(y_train.tolist())
    sample_weights = [1.0 / class_counts[label.item()] for label in y_train]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, sampler=sampler, drop_last=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    # 4. Instantiate Head, Optimizer & Criterion
    head = HabitusFusionMLPHead(in_features=feature_dim, num_classes=num_classes, dropout_p=DROPOUT_RATE).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=4, factor=0.5)

    best_loss = float("inf")
    save_path = os.path.join(output_dir, "best_habitus_head.pth")

    # 5. Training Loop
    print("\n--- Training Habitus Fusion MLP Head ---")
    for epoch in range(NUM_EPOCHS):
        head.train()
        train_loss = 0.0
        for feats, labels in train_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = head(feats)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * feats.size(0)

        # Evaluate on test set
        head.eval()
        val_loss, val_total = 0.0, 0
        with torch.no_grad():
            for feats, labels in test_loader:
                feats, labels = feats.to(DEVICE), labels.to(DEVICE)
                logits = head(feats)
                val_loss += criterion(logits, labels).item() * feats.size(0)
                val_total += labels.size(0)

        val_loss /= val_total
        scheduler.step(val_loss)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(head.state_dict(), save_path)

        if (epoch + 1) % 10 == 0 or epoch == NUM_EPOCHS - 1:
            print(f"Epoch [{epoch+1:02d}/{NUM_EPOCHS}] | Train Loss: {train_loss / len(X_train):.4f} | Val Loss: {val_loss:.4f}")

    # 6. Test Set Inference Using Best Weights
    head.load_state_dict(torch.load(save_path))
    head.eval()

    all_y_true, all_y_pred, records = [], [], []
    image_idx = 0
    with torch.no_grad():
        for feats, labels in test_loader:
            feats = feats.to(DEVICE)
            probs = torch.softmax(head(feats), dim=1)
            top_probs, top_indices = torch.topk(probs, k=min(5, num_classes), dim=1)
            predicted = probs.argmax(dim=1)

            all_y_true.extend(labels.tolist())
            all_y_pred.extend(predicted.cpu().tolist())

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

    # 7. Generate Reports
    generate_experiment_reports(
        records_df=pd.DataFrame(records),
        all_y_true=all_y_true,
        all_y_pred=all_y_pred,
        species_names=species_names,
        train_real=train_real,
        output_dir=output_dir,
        model_title=f"{model_name.upper()} Habitus Fusion MLP",
        gain_threshold=GAIN_THRESHOLD
    )

    # 8. Log Run & Architecture Metadata to MLflow and JSON
    acc = (np.array(all_y_true) == np.array(all_y_pred)).mean()
    tracker = SpidexTracker()
    tracker.log_experiment(
        experiment_name=exp_name,
        hyperparameters={
            "backbone": model_name,
            "head_type": "HabitusFusionMLPHead",
            "dorsal_dim": 128,
            "habitus_dim": 256,
            "sample_embedding_dim": 68,
            "dropout": DROPOUT_RATE,
            "lr": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "epochs": NUM_EPOCHS,
            "input_size": INPUT_SIZE
        },
        metrics={
            "test_accuracy": float(acc),
            "best_val_loss": float(best_loss),
            "test_samples": len(test_real)
        },
        species_names=species_names,
        train_samples=train_samples,
        test_real=test_real,
        output_dir=output_dir,
        head_module=head
    )


if __name__ == "__main__":
    main()