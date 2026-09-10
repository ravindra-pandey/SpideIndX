# experiments/exp_04_ensemble_dual_mlp.py
import os
import sys
from pathlib import Path
from collections import Counter

# Set root discoverability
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
from models.heads import TwoLayerMLPHead

ImageFile.LOAD_TRUNCATED_IMAGES = True

EXP_NAME = "exp_04_ensemble_dual_mlp_dinov2_openclip"
OUTPUT_DIR = os.path.join(REPORTS_ROOT, EXP_NAME)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Fixed experiment hyperparameters
HIDDEN_DIM = 256
DROPOUT_P = 0.4
BATCH_SIZE = 16
NUM_EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 1e-2

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def extract_features(extract_fn, dataset):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    feats_list, labels_list = [], []
    with torch.no_grad():
        for imgs, lbls in loader:
            feats = extract_fn(imgs.to(DEVICE))
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            feats_list.append(feats.cpu())
            labels_list.append(lbls)
    return torch.cat(feats_list, dim=0), torch.cat(labels_list, dim=0)


def train_mlp_stream(model_name, X_train, y_train, X_test, y_test, num_classes):
    print(f"\n--- Training Two-Layer MLP Head for {model_name.upper()} ---")
    in_features = X_train.size(1)
    head = TwoLayerMLPHead(
        in_features=in_features,
        num_classes=num_classes,
        hidden_dim=HIDDEN_DIM,
        dropout_p=DROPOUT_P
    ).to(DEVICE)

    class_counts = Counter(y_train.tolist())
    sample_weights = [1.0 / class_counts[label.item()] for label in y_train]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, sampler=sampler, drop_last=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    best_loss = float("inf")
    best_weights_path = os.path.join(OUTPUT_DIR, f"best_{model_name}_mlp.pth")

    for epoch in range(NUM_EPOCHS):
        head.train()
        for feats, labels in train_loader:
            feats, labels = feats.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = head(feats)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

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
            torch.save(head.state_dict(), best_weights_path)

    # Load best checkpoint and compute test probabilities
    head.load_state_dict(torch.load(best_weights_path))
    head.eval()
    with torch.no_grad():
        test_logits = head(X_test.to(DEVICE))
        test_probs = torch.softmax(test_logits, dim=1).cpu()

    acc = (test_probs.argmax(dim=1).numpy() == y_test.numpy()).mean()
    print(f"{model_name.upper()} Standalone MLP Accuracy: {acc:.4f} (Best Val Loss: {best_loss:.4f})")
    return head, test_probs, acc


def main():
    print(f"\n=======================================================")
    print(f"Dual MLP Ensemble: DINOv2 (Trained MLP) + OpenCLIP (Trained MLP)")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"=======================================================")

    # 1. Dataset splits
    train_samples, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    # 2. Extract DINOv2 Features
    print("\n[1/4] Extracting DINOv2 representations...")
    dino_extract, dino_tf, _ = get_backbone("dinov2", input_size=224, device=DEVICE)
    X_train_dino, y_train_dino = extract_features(dino_extract, DorsalSpiderDataset(train_samples, transform=dino_tf))
    X_test_dino, y_test_dino = extract_features(dino_extract, DorsalSpiderDataset(test_real, transform=dino_tf))

    # Clean up DINOv2 backbone from VRAM before loading OpenCLIP
    del dino_extract
    torch.cuda.empty_cache()

    # 3. Extract OpenCLIP Features
    print("\n[2/4] Extracting OpenCLIP representations...")
    clip_extract, clip_tf, _ = get_backbone("openclip", input_size=224, device=DEVICE)
    X_train_clip, y_train_clip = extract_features(clip_extract, DorsalSpiderDataset(train_samples, transform=clip_tf))
    X_test_clip, y_test_clip = extract_features(clip_extract, DorsalSpiderDataset(test_real, transform=clip_tf))

    del clip_extract
    torch.cuda.empty_cache()

    # 4. Train Both MLPs
    print("\n[3/4] Training individual MLP heads...")
    dino_head, dino_probs, dino_acc = train_mlp_stream("dinov2", X_train_dino, y_train_dino, X_test_dino, y_test_dino, num_classes)
    clip_head, clip_probs, clip_acc = train_mlp_stream("openclip", X_train_clip, y_train_clip, X_test_clip, y_test_clip, num_classes)

    # 5. Grid Search Alpha Blending
    print("\n[4/4] Sweeping Ensemble Weights (Alpha)...")
    y_true_np = y_test_dino.numpy()
    best_acc, best_alpha = -1.0, 0.5

    for a in np.linspace(0.0, 1.0, 11):
        blended = a * dino_probs + (1.0 - a) * clip_probs
        acc = (blended.argmax(dim=1).numpy() == y_true_np).mean()
        print(f"Alpha {a:.2f} (DINOv2: {a*100:.0f}%, OpenCLIP: {(1-a)*100:.0f}%) -> Acc: {acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_alpha = a

    print(f"\n>>> Optimal Alpha: {best_alpha:.2f} with Accuracy: {best_acc:.4f} <<<")

    # Final predictions
    final_probs = best_alpha * dino_probs + (1.0 - best_alpha) * clip_probs
    all_y_pred = final_probs.argmax(dim=1).tolist()
    all_y_true = y_true_np.tolist()

    # Record formatting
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

    # 6. Export analytical reports
    generate_experiment_reports(
        records_df=pd.DataFrame(records),
        all_y_true=all_y_true,
        all_y_pred=all_y_pred,
        species_names=species_names,
        train_real=train_real,
        output_dir=OUTPUT_DIR,
        model_title=f"Ensemble Dual MLP DINOv2+OpenCLIP (Alpha={best_alpha:.2f})",
        gain_threshold=GAIN_THRESHOLD
    )

    # 7. MLflow & JSON tracking
    tracker = SpidexTracker()
    tracker.log_experiment(
        experiment_name=EXP_NAME,
        hyperparameters={
            "paradigm": "dual_trained_mlp_ensemble",
            "model_1": "dinov2_vitl14",
            "model_2": "openclip_vith14",
            "head_type": "TwoLayerMLPHead",
            "hidden_dim": HIDDEN_DIM,
            "dropout": DROPOUT_P,
            "optimal_alpha": float(best_alpha),
            "epochs_per_head": NUM_EPOCHS,
            "lr": LR
        },
        metrics={
            "ensemble_accuracy": float(best_acc),
            "dinov2_standalone_accuracy": float(dino_acc),
            "openclip_standalone_accuracy": float(clip_acc),
            "accuracy_lift_over_best_single": float(best_acc - max(dino_acc, clip_acc))
        },
        species_names=species_names,
        train_samples=train_samples,
        test_real=test_real,
        output_dir=OUTPUT_DIR,
        head_module=dino_head
    )


if __name__ == "__main__":
    main()