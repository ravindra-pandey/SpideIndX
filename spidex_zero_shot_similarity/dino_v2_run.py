import os
import re
import random
import torch
import numpy as np
import pandas as pd
from collections import Counter
from PIL import Image, ImageOps, ImageFile
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

ImageFile.LOAD_TRUNCATED_IMAGES = True

# --- PATH CONFIGURATION ---
BASE_PATH = "/content/drive/MyDrive/spidex-dataset"
REPORTS_ROOT = "/content/drive/MyDrive/spidex-reports"
OUTPUT_DIR = os.path.join(REPORTS_ROOT, "dinov2_latent")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff")
GAIN_THRESHOLD = 0.25

# --- PREPROCESSING ---
class ResizeWithPadding:
    def __init__(self, size=224, fill=(255, 255, 255)):
        self.size = size
        self.fill = fill

    def __call__(self, image):
        image = image.copy()
        image.thumbnail((self.size, self.size), Image.Resampling.LANCZOS)
        new_image = Image.new("RGB", (self.size, self.size), self.fill)
        left = (self.size - image.width) // 2
        top = (self.size - image.height) // 2
        new_image.paste(image, (left, top))
        return new_image

transform_eval = transforms.Compose([
    ResizeWithPadding(size=224, fill=(255, 255, 255)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class DorsalSpiderDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = Image.open(sample["path"])
        image = ImageOps.exif_transpose(image).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, sample["label"]

    def __len__(self):
        return len(self.samples)

def list_species(folder):
    if not os.path.isdir(folder):
        return []
    return [d.strip() for d in os.listdir(folder) if not d.startswith(".") and os.path.isdir(os.path.join(folder, d))]

def normalize_stem(text):
    stem = os.path.splitext(os.path.basename(text))[0].lower()
    stem = re.sub(r"(_aug|_augmented)[_-]?\d+$", "", stem)
    stem = re.sub(r"_original$", "", stem)
    stem = re.sub(r"[^a-z0-9]+", "_", stem)
    return stem.strip("_")

def load_data_splits():
    orig_path = os.path.join(BASE_PATH, "original_dataset")
    down_path = os.path.join(BASE_PATH, "downloaded_dataset")
    aug_orig_path = os.path.join(BASE_PATH, "augmented_dataset", "original_augmented_dataset")
    aug_down_path = os.path.join(BASE_PATH, "augmented_dataset", "downloaded_augmented_dataset")

    species_names = sorted(list(set(list_species(orig_path) + list_species(down_path))))
    class_to_idx = {species: idx for idx, species in enumerate(species_names)}

    def collect_samples(dataset_path, source_name):
        samples = []
        for species in species_names:
            species_dir = None
            if os.path.isdir(dataset_path):
                for folder in os.listdir(dataset_path):
                    if folder.strip() == species:
                        species_dir = os.path.join(dataset_path, folder)
                        break
            if species_dir is None:
                continue

            label = class_to_idx[species]
            for root_dir, _, files in os.walk(species_dir):
                for fname in sorted(files):
                    if not fname.startswith(".") and fname.lower().endswith(VALID_EXTENSIONS):
                        samples.append({
                            "path": os.path.join(root_dir, fname),
                            "label": label,
                            "species": species,
                            "stem": os.path.splitext(fname)[0],
                            "source": source_name
                        })
        return samples

    real_samples = collect_samples(orig_path, "original") + collect_samples(down_path, "downloaded")
    
    class_to_samples = {}
    for sample in real_samples:
        class_to_samples.setdefault(sample["label"], []).append(sample)

    train_real, test_real = [], []
    for label, samples in class_to_samples.items():
        random.shuffle(samples)
        n = len(samples)
        if n < 2:
            train_real.extend(samples)
        else:
            split_point = max(1, int(n * 0.80))
            if split_point >= n:
                split_point = n - 1
            train_real.extend(samples[:split_point])
            test_real.extend(samples[split_point:])

    # Match pre-generated augmentations strictly for training samples
    train_keys = {}
    for sample in train_real:
        key = (sample["source"], sample["species"])
        train_keys.setdefault(key, set()).add(normalize_stem(sample["stem"]))

    augmented_train = []
    for source_name, aug_root in [("original", aug_orig_path), ("downloaded", aug_down_path)]:
        if not os.path.isdir(aug_root):
            continue
        for species in species_names:
            species_dir = None
            for folder in os.listdir(aug_root):
                if folder.strip() == species:
                    species_dir = os.path.join(aug_root, folder)
                    break
            if species_dir is None:
                continue
            
            label = class_to_idx[species]
            allowed_stems = train_keys.get((source_name, species), set())
            
            for root_dir, _, files in os.walk(species_dir):
                for fname in sorted(files):
                    if fname.startswith(".") or not fname.lower().endswith(VALID_EXTENSIONS):
                        continue
                    aug_stem = normalize_stem(fname)
                    if aug_stem in allowed_stems or any(aug_stem.startswith(st) for st in allowed_stems):
                        augmented_train.append({
                            "path": os.path.join(root_dir, fname),
                            "label": label,
                            "species": species,
                            "stem": os.path.splitext(fname)[0],
                            "source": source_name + "_augmented"
                        })

    train_samples = train_real + augmented_train
    random.shuffle(train_samples)
    return train_samples, test_real, train_real, species_names

# --- LATENT SPACE SIMILARITY EXECUTION ---
def run_latent_similarity():
    print(f"Device: {DEVICE}")
    train_samples, test_real, train_real, species_names = load_data_splits()
    num_classes = len(species_names)
    baseline_prob = 1.0 / num_classes

    print(f"Species count: {num_classes}")
    print(f"Total training representations (Real + Aug): {len(train_samples)}")
    print(f"Total test samples (Real only): {len(test_real)}")

    train_loader = DataLoader(DorsalSpiderDataset(train_samples, transform=transform_eval), batch_size=16, shuffle=False)
    test_loader = DataLoader(DorsalSpiderDataset(test_real, transform=transform_eval), batch_size=16, shuffle=False)

    print("\nLoading pre-trained DINOv2 backbone (ViT-L/14)...")
    backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14').to(DEVICE)
    backbone.eval()

    # Step 1: Compute Class Prototypes in Latent Space
    print("Computing class centroid vectors in latent space...")
    class_prototypes = {i: [] for i in range(num_classes)}

    with torch.no_grad():
        for imgs, labels in train_loader:
            imgs = imgs.to(DEVICE)
            feats = backbone(imgs)
            if isinstance(feats, tuple):
                feats = feats[0]
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            for feat, label in zip(feats, labels):
                class_prototypes[label.item()].append(feat.cpu())

    proto_matrix = torch.stack([
        torch.stack(class_prototypes[c]).mean(dim=0) if len(class_prototypes[c]) > 0 else torch.zeros(1024)
        for c in range(num_classes)
    ]).to(DEVICE)
    proto_matrix = proto_matrix / proto_matrix.norm(p=2, dim=-1, keepdim=True)

    # Step 2: Test Set Inference via Cosine Similarity
    print("Running zero-training similarity matching on test set...")
    all_y_true = []
    all_y_pred = []
    records = []
    image_idx = 0

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            feats = backbone(imgs)
            if isinstance(feats, tuple):
                feats = feats[0]
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True)
            
            sims = torch.mm(feats, proto_matrix.T)
            probs = torch.softmax(sims, dim=1)

            top_probs, top_indices = torch.topk(probs, k=min(5, num_classes), dim=1)
            _, predicted = probs.max(1)

            all_y_true.extend(labels.cpu().numpy().tolist())
            all_y_pred.extend(predicted.cpu().numpy().tolist())

            for i in range(imgs.size(0)):
                true_label = labels[i].item()
                true_species = species_names[true_label]

                for rank in range(top_probs.size(1)):
                    pred_label = top_indices[i, rank].item()
                    confidence = top_probs[i, rank].item()
                    records.append({
                        "image_idx": image_idx,
                        "true_species": true_species,
                        "rank": rank + 1,
                        "pred_species": species_names[pred_label],
                        "confidence": confidence,
                        "confidence_gain": confidence - baseline_prob,
                        "is_correct": int(pred_label == true_label)
                    })
                image_idx += 1

    df = pd.DataFrame(records)

    # --- SAVE 1: CLASSIFICATION REPORT ---
    report_str = classification_report(
        all_y_true, all_y_pred,
        labels=list(range(len(species_names))),
        target_names=species_names,
        zero_division=0
    )
    print("\nClassification Report:\n", report_str)
    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(report_str)

    # --- SAVE 2: CONFUSION MATRIX ---
    cm = confusion_matrix(all_y_true, all_y_pred, labels=list(range(len(species_names))))
    plt.figure(figsize=(12, 9))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=species_names, yticklabels=species_names)
    plt.xlabel("Predicted Species")
    plt.ylabel("True Species")
    plt.title("Confusion Matrix - DINOv2 Latent Similarity")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
    plt.close()

    # --- SAVE 3: TOP-1 CONFIDENCE GAIN LOG ---
    display_df = df[df["rank"] == 1].copy()
    display_df["confidence"] = display_df["confidence"].round(4)
    display_df["confidence_gain"] = display_df["confidence_gain"].round(4)
    gain_log_str = display_df[[
        "image_idx", "true_species", "rank", "pred_species", "confidence", "confidence_gain", "is_correct"
    ]].to_string(index=False)
    with open(os.path.join(OUTPUT_DIR, "top1_confidence_gain.txt"), "w") as f:
        f.write(gain_log_str)

    # --- SAVE 4: TABLE 1 (IMAGE-WISE ANALYSIS) ---
    top1_df = df[df["rank"] == 1].copy().reset_index(drop=True)
    top1_df["Sl.No"] = top1_df.index + 1

    top1_df["Prediction Possible? (Gain > 0.25)"] = top1_df["confidence_gain"].apply(
        lambda x: "Yes" if x > GAIN_THRESHOLD else "No"
    )
    top1_df["Prediction Correct?"] = top1_df["is_correct"].apply(
        lambda x: "Yes" if x == 1 else "No"
    )
    top1_df.loc[
        top1_df["Prediction Possible? (Gain > 0.25)"] == "No",
        "Prediction Correct?"
    ] = "NA"

    table1 = top1_df[[
        "Sl.No",
        "true_species",
        "Prediction Possible? (Gain > 0.25)",
        "Prediction Correct?"
    ]].copy()
    table1.columns = [
        "Sl.No",
        "Species",
        "Prediction Possible? (Gain > 0.25)",
        "Prediction Correct?"
    ]

    table1_path = os.path.join(OUTPUT_DIR, "table1_imagewise_analysis.csv")
    table1.to_csv(table1_path, index=False)

    # --- SAVE 5: TABLE 2 (SPECIES-WISE PREDICTION SUMMARY) ---
    train_real_counts = Counter([s["species"] for s in train_real])
    summary_rows = []

    for species, group in top1_df.groupby("true_species"):
        total_test = len(group)
        possible_count = (group["Prediction Possible? (Gain > 0.25)"] == "Yes").sum()
        possible_pct = round(possible_count / total_test, 4)

        possible_group = group[group["Prediction Possible? (Gain > 0.25)"] == "Yes"]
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
    table2_path = os.path.join(OUTPUT_DIR, "table2_species_summary.csv")
    table2.to_csv(table2_path, index=False)

    print("\n" + "=" * 70)
    print("TABLE 2 : SPECIES-WISE PREDICTION SUMMARY")
    print("=" * 70)
    print(table2.to_string(index=False))
    print(f"\nAll 5 analytical reports saved directly to: {OUTPUT_DIR}")

if __name__ == "__main__":
    run_latent_similarity()