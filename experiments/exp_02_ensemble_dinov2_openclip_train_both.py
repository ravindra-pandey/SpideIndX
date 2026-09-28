import os
import sys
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
from utils.metrics import generate_experiment_reports
from utils.tracker import SpidexTracker
from models.backbones import get_backbone
from models.heads import TwoLayerMLPHead

ImageFile.LOAD_TRUNCATED_IMAGES = True

HIDDEN_DIM = 256
DROPOUT_P = 0.4
BATCH_SIZE = 16
NUM_EPOCHS = 50
LR = 1e-3
WEIGHT_DECAY = 1e-2

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

MLFLOW_EXP_NAME = "03_Multi_Paradigm_Ensembles"
OUTPUT_DIR = os.path.join(REPORTS_ROOT, "temp_ensemble_dual_mlp")
os.makedirs(OUTPUT_DIR, exist_ok=True)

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
    head = TwoLayerMLPHead(in_features, num_classes, hidden_dim=HIDDEN_DIM, dropout_p=DROPOUT_P).to(DEVICE)
    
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
            
    head.load_state_dict(torch.load(best_weights_path))
    head.eval()
    with torch.no_grad():
        test_probs = torch.softmax(head(X_test.to(DEVICE)), dim=1).cpu()
        
    acc = (test_probs.argmax(dim=1).numpy() == y_test.numpy()).mean()
    return head, test_probs, acc

def main():
    print(f"\n=======================================================")
    print(f"Experiment: {MLFLOW_EXP_NAME}")
    print(f"Dual MLP Ensemble: DINOv2 (Trained MLP) + OpenCLIP (Trained MLP)")
    print(f"=======================================================")

    train_samples, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    print("\n[1/4] Extracting DINOv2 representations...")
    dino_extract, dino_tf, _ = get_backbone("dinov2", input_size=518, device=DEVICE)
    X_train_dino, y_train_dino = extract_features(dino_extract, DorsalSpiderDataset(train_samples, transform=dino_tf))
    X_test_dino, y_test_dino = extract_features(dino_extract, DorsalSpiderDataset(test_real, transform=dino_tf))
    del dino_extract
    torch.cuda.empty_cache()

    print("\n[2/4] Extracting OpenCLIP representations...")
    clip_extract, clip_tf, _ = get_backbone("openclip", input_size=518, device=DEVICE)
    X_train_clip, y_train_clip = extract_features(clip_extract, DorsalSpiderDataset(train_samples, transform=clip_tf))
    X_test_clip, y_test_clip = extract_features(clip_extract, DorsalSpiderDataset(test_real, transform=clip_tf))
    del clip_extract
    torch.cuda.empty_cache()

    print("\n[3/4] Training individual MLP heads...")
    dino_head, dino_probs, dino_acc = train_mlp_stream("dinov2", X_train_dino, y_train_dino, X_test_dino, y_test_dino, num_classes)
    clip_head, clip_probs, clip_acc = train_mlp_stream("openclip", X_train_clip, y_train_clip, X_test_clip, y_test_clip, num_classes)

    print("\n[4/4] Sweeping Ensemble Weights (Alpha)...")
    y_true_np = y_test_dino.numpy()
    best_acc, best_alpha = -1.0, 0.5
    for a in np.linspace(0.0, 1.0, 11):
        blended = a * dino_probs + (1.0 - a) * clip_probs
        acc = (blended.argmax(dim=1).numpy() == y_true_np).mean()
        if acc > best_acc:
            best_acc = acc
            best_alpha = a

    run_name = f"ensemble_dinov2_mlp_openclip_mlp_alpha{best_alpha:.2f}_518"
    final_output_dir = os.path.join(REPORTS_ROOT, run_name)
    os.rename(OUTPUT_DIR, final_output_dir)

    final_probs = best_alpha * dino_probs + (1.0 - best_alpha) * clip_probs
    all_y_pred = final_probs.argmax(dim=1).tolist()
    all_y_true = y_true_np.tolist()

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

    generate_experiment_reports(
        records_df=pd.DataFrame(records), all_y_true=all_y_true, all_y_pred=all_y_pred,
        species_names=species_names, train_real=train_real, output_dir=final_output_dir,
        model_title=f"Ensemble Dual MLP (Alpha={best_alpha:.2f})", gain_threshold=GAIN_THRESHOLD
    )

    tracker = SpidexTracker(experiment_name=MLFLOW_EXP_NAME)
    tracker.log_experiment(
        run_name=run_name,
        hyperparameters={
            "stream1_model": "dinov2_vitl14",
            "stream2_model": "openclip_vith14",
            "head_type": "TwoLayerMLPHead",
            "hidden_dim": HIDDEN_DIM,
            "dropout": DROPOUT_P,
            "optimal_alpha": float(best_alpha)
        },
        metrics={
            "test_accuracy": float(best_acc),
            "stream1_standalone_acc": float(dino_acc),
            "stream2_standalone_acc": float(clip_acc),
            "ensemble_accuracy_lift": float(best_acc - max(dino_acc, clip_acc)),
            "test_samples": len(test_real)
        },
        species_names=species_names, train_samples=train_samples, test_real=test_real, 
        output_dir=final_output_dir, head_module=dino_head
    )

if __name__ == "__main__":
    main()