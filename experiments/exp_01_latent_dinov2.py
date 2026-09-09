import os
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))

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

MODEL_NAME = "dinov2"
EXP_NAME = f"exp01_zeroshot_{MODEL_NAME}"
OUTPUT_DIR = os.path.join(REPORTS_ROOT, EXP_NAME)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def main():
    print(f"\n=======================================================")
    print(f"Running Zero-Shot Latent Experiment: {MODEL_NAME.upper()}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print(f"=======================================================")

    train_samples, test_real, train_real, species_names, class_to_idx = load_dataset_splits(BASE_PATH)
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    extract_fn, eval_transform, feature_dim = get_backbone(MODEL_NAME, input_size=224, device=DEVICE)

    train_loader = DataLoader(DorsalSpiderDataset(train_samples, transform=eval_transform), batch_size=16, shuffle=False, num_workers=2)
    test_loader = DataLoader(DorsalSpiderDataset(test_real, transform=eval_transform), batch_size=16, shuffle=False, num_workers=2)

    # 1. Compute Prototypes
    class_prototypes = {i: [] for i in range(num_classes)}
    with torch.no_grad():
        for imgs, labels in train_loader:
            feats = extract_fn(imgs.to(DEVICE))
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            for feat, label in zip(feats, labels):
                class_prototypes[label.item()].append(feat.cpu())

    proto_matrix = torch.stack([
        torch.stack(class_prototypes[c]).mean(dim=0) if len(class_prototypes[c]) > 0 else torch.zeros(feature_dim)
        for c in range(num_classes)
    ]).to(DEVICE)
    proto_matrix = proto_matrix / proto_matrix.norm(p=2, dim=-1, keepdim=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.save({"proto_matrix": proto_matrix.cpu(), "species_names": species_names, "class_to_idx": class_to_idx},
               os.path.join(OUTPUT_DIR, "class_prototypes.pt"))

    # 2. Similarity Inference on Test Set
    all_y_true, all_y_pred, records = [], [], []
    image_idx = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            feats = extract_fn(imgs.to(DEVICE))
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            sims = torch.mm(feats, proto_matrix.T) / TEMPERATURE
            probs = torch.softmax(sims, dim=1)
            top_probs, top_indices = torch.topk(probs, k=min(5, num_classes), dim=1)
            predicted = probs.argmax(dim=1)

            all_y_true.extend(labels.cpu().tolist())
            all_y_pred.extend(predicted.cpu().tolist())

            for i in range(imgs.size(0)):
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

    # 3. Generate Analytical Reports
    generate_experiment_reports(
        records_df=pd.DataFrame(records),
        all_y_true=all_y_true,
        all_y_pred=all_y_pred,
        species_names=species_names,
        train_real=train_real,
        output_dir=OUTPUT_DIR,
        model_title=f"{MODEL_NAME.upper()} Latent Prototypes",
        gain_threshold=GAIN_THRESHOLD
    )

    # 4. Log to MLflow & Generate JSON Metadata
    acc = (np.array(all_y_true) == np.array(all_y_pred)).mean()
    tracker = SpidexTracker()
    tracker.log_experiment(
        experiment_name=EXP_NAME,
        hyperparameters={"model": MODEL_NAME, "input_size": 224, "temperature": TEMPERATURE, "paradigm": "zero_shot_latent"},
        metrics={"test_accuracy": float(acc), "test_samples": len(test_real)},
        species_names=species_names,
        train_samples=train_samples,
        test_real=test_real,
        output_dir=OUTPUT_DIR,
        head_module=None
    )


if __name__ == "__main__":
    main()