import csv
import os
import warnings

import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)

METRIC_FIELDS = (
    "accuracy",
    "macro_f1",
    "balanced_accuracy",
    "macro_precision",
    "macro_recall",
)

EPOCH_COLUMNS = (
    "epoch",
    "train_loss",
    "val_loss",
    "train_accuracy",
    "val_accuracy",
    "train_macro_f1",
    "val_macro_f1",
    "train_balanced_accuracy",
    "val_balanced_accuracy",
    "train_macro_precision",
    "val_macro_precision",
    "train_macro_recall",
    "val_macro_recall",
    "lr",
    "lr_head",
)


def classification_scores(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0:
        return {name: 0.0 for name in METRIC_FIELDS}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        return {
            "accuracy": float((y_true == y_pred).mean()),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        }


def score_loader(forward_fn, loader, device):
    """Score a loader in the caller's current mode. Call this under model.eval()."""
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            logits, labels = forward_fn(batch)
            logits = logits.to(device)
            if torch.is_tensor(labels):
                labels = labels.to(device)
            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).detach().cpu().tolist())
    return classification_scores(y_true, y_pred)


def learning_rates(optimizer):
    groups = optimizer.param_groups
    lr = float(groups[0]["lr"])
    lr_head = float(groups[1]["lr"]) if len(groups) > 1 else None
    return lr, lr_head


def build_epoch_row(epoch, train_loss, val_loss, train_scores, val_scores, lr, lr_head=None):
    row = {
        "epoch": int(epoch) + 1,
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "lr": float(lr),
    }
    for split, scores in (("train", train_scores), ("val", val_scores)):
        for name in METRIC_FIELDS:
            row[f"{split}_{name}"] = float(scores[name])
    if lr_head is not None:
        row["lr_head"] = float(lr_head)
    return row


def _ordered_keys(row):
    keys = [key for key in EPOCH_COLUMNS if key in row]
    keys.extend(key for key in row if key not in keys)
    return keys


class EpochMetricLogger:
    def __init__(self, output_dir, filename="epoch_metrics.csv"):
        os.makedirs(output_dir, exist_ok=True)
        self.path = os.path.join(output_dir, filename)
        if os.path.exists(self.path):
            os.remove(self.path)
        self.rows = []

    def log(self, row):
        self.rows.append(dict(row))
        write_header = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=_ordered_keys(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def as_series(self, prefix=""):
        if not self.rows:
            return {}
        keys = [key for key in _ordered_keys(self.rows[0]) if key != "epoch"]
        return {
            f"{prefix}{key}": [float(row[key]) for row in self.rows]
            for key in keys
        }


def write_alpha_sweep(output_dir, rows):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "alpha_sweep.csv")
    fieldnames = ("alpha", "accuracy", "macro_f1")
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fieldnames})
    return {
        "blend_accuracy": [float(row["accuracy"]) for row in rows],
        "blend_macro_f1": [float(row["macro_f1"]) for row in rows],
    }
