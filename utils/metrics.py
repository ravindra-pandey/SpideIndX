# utils/metrics.py
import os
import json
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    balanced_accuracy_score
)
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_multiclass_auc(y_true, y_probs, num_classes):
    """Computes Macro One-vs-Rest AUC-ROC, handling edge cases gracefully."""
    present_classes = np.unique(y_true)
    if len(present_classes) < 2:
        return 0.0
    try:
        return float(roc_auc_score(
            y_true,
            y_probs,
            multi_class="ovr",
            average="macro",
            labels=list(range(num_classes))
        ))
    except Exception:
        try:
            return float(roc_auc_score(
                y_true,
                y_probs[:, present_classes],
                multi_class="ovr",
                average="macro"
            ))
        except Exception:
            return 0.0


def generate_experiment_reports(
    records_df,
    all_y_true,
    all_y_pred,
    species_names,
    train_real,
    output_dir,
    all_y_probs=None,
    model_title="Model",
    gain_threshold=0.1
):
    os.makedirs(output_dir, exist_ok=True)
    num_classes = len(species_names)
    y_true_arr = np.array(all_y_true)
    y_pred_arr = np.array(all_y_pred)

    # 1. Classification Report
    report_str = classification_report(
        all_y_true,
        all_y_pred,
        labels=list(range(num_classes)),
        target_names=species_names,
        zero_division=0
    )
    with open(os.path.join(output_dir, "classification_report.txt"), "w") as f:
        f.write(report_str)

    # 2. Confusion Matrix Plot
    cm = confusion_matrix(all_y_true, all_y_pred, labels=list(range(num_classes)))
    plt.figure(figsize=(12, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=species_names, yticklabels=species_names)
    plt.xlabel("Predicted Species")
    plt.ylabel("True Species")
    plt.title(f"Confusion Matrix - {model_title}")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

    # 3. Top-1 Confidence Gain Log
    top1_df = records_df[records_df["rank"] == 1].copy().reset_index(drop=True)
    display_df = top1_df.copy()
    display_df["confidence"] = display_df["confidence"].round(4)
    display_df["confidence_gain"] = display_df["confidence_gain"].round(4)
    with open(os.path.join(output_dir, "top1_confidence_gain.txt"), "w") as f:
        f.write(display_df[[
            "image_idx", "true_species", "rank", "pred_species", "confidence", "confidence_gain", "is_correct"
        ]].to_string(index=False))

    # 4. Table 1 (Image-Wise Analysis)
    top1_df["Sl.No"] = np.arange(1, len(top1_df) + 1)
    top1_df[f"Prediction Possible? (Gain > {gain_threshold})"] = top1_df["confidence_gain"].apply(
        lambda x: "Yes" if x > gain_threshold else "No"
    )
    top1_df["Prediction Correct?"] = top1_df["is_correct"].apply(
        lambda x: "Yes" if x == 1 else "No"
    )
    top1_df.loc[
        top1_df[f"Prediction Possible? (Gain > {gain_threshold})"] == "No",
        "Prediction Correct?"
    ] = "NA"
    table1 = top1_df[[
        "Sl.No", "true_species", f"Prediction Possible? (Gain > {gain_threshold})", "Prediction Correct?"
    ]].copy()
    table1.columns = ["Sl.No", "Species", f"Prediction Possible? (Gain > {gain_threshold})", "Prediction Correct?"]
    table1.to_csv(os.path.join(output_dir, "table1_imagewise_analysis.csv"), index=False)

    # 5. Table 2 (Species-Wise Summary)
    train_real_counts = Counter([s["species"] for s in train_real])
    summary_rows = []
    for species, group in top1_df.groupby("true_species"):
        total_test = len(group)
        possible_count = (group[f"Prediction Possible? (Gain > {gain_threshold})"] == "Yes").sum()
        possible_pct = round(possible_count / total_test, 4)
        possible_group = group[group[f"Prediction Possible? (Gain > {gain_threshold})"] == "Yes"]
        if len(possible_group) > 0:
            accuracy = round((possible_group["Prediction Correct?"] == "Yes").sum() / len(possible_group), 4)
        else:
            accuracy = "N/A"
        summary_rows.append({
            "Species": species,
            "Prediction Possible Percentage": possible_pct,
            "Prediction Accuracy": accuracy,
            "Number of Training Samples (Pre-Augmentation)": train_real_counts.get(species, 0)
        })
    table2 = pd.DataFrame(summary_rows).sort_values("Species").reset_index(drop=True)
    table2.to_csv(os.path.join(output_dir, "table2_species_summary.csv"), index=False)

    # 6. Additional Diagnostic Metrics (Macro AUC-ROC, Macro F1, Balanced Accuracy)
    acc = float((y_true_arr == y_pred_arr).mean())
    macro_f1 = float(f1_score(all_y_true, all_y_pred, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(all_y_true, all_y_pred))
    
    macro_auc = 0.0
    if all_y_probs is not None:
        y_probs_arr = np.array(all_y_probs)
        macro_auc = calculate_multiclass_auc(y_true_arr, y_probs_arr, num_classes)
        # Save full probabilities matrix into run directory
        np.save(os.path.join(output_dir, "test_predicted_probabilities.npy"), y_probs_arr)

    metrics_dict = {
        "test_accuracy": acc,
        "macro_auc_roc": macro_auc,
        "macro_f1": macro_f1,
        "balanced_accuracy": bal_acc,
        "test_samples": len(all_y_true),
        "train_samples": len(train_real)
    }

    with open(os.path.join(output_dir, "extended_metrics_summary.json"), "w") as f:
        json.dump(metrics_dict, f, indent=2)

    print(f"\n[Artifacts Exported] All 6 analytical reports & arrays saved to: {output_dir}")
    print(f"--> Test Accuracy: {acc:.4f} | Macro AUC-ROC: {macro_auc:.4f} | Macro F1: {macro_f1:.4f} | Balanced Acc: {bal_acc:.4f}")
    return metrics_dict