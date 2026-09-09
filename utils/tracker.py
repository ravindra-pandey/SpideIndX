import os
import json
import hashlib
from pathlib import Path
import pandas as pd
import torch.nn as nn
import mlflow
import mlflow.data
from mlflow.data.pandas_dataset import from_pandas
from config.settings import MLFLOW_TRACKING_DIR, MLFLOW_EXPERIMENT_NAME


class SpidexTracker:
    def __init__(self):
        Path(MLFLOW_TRACKING_DIR).mkdir(parents=True, exist_ok=True)
        db_path = os.path.join(MLFLOW_TRACKING_DIR, "mlflow.db")
        mlflow.set_tracking_uri(f"sqlite:///{db_path}")
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    @staticmethod
    def _get_dataset_hash(train_samples, test_real):
        all_paths = sorted([s["path"] for s in train_samples] + [s["path"] for s in test_real])
        return hashlib.sha256("".join(all_paths).encode("utf-8")).hexdigest()[:12]

    def log_experiment(
        self,
        experiment_name: str,
        hyperparameters: dict,
        metrics: dict,
        species_names: list,
        train_samples: list,
        test_real: list,
        output_dir: str,
        head_module: nn.Module = None
    ):
        os.makedirs(output_dir, exist_ok=True)

        # 1. Build architecture and shapes summary
        head_info = {}
        if head_module is not None:
            head_info = {
                "head_class": head_module.__class__.__name__,
                "total_trainable_params": sum(p.numel() for p in head_module.parameters() if p.requires_grad),
                "layer_shapes": {name: list(param.shape) for name, param in head_module.named_parameters()},
                "architecture_repr": str(head_module)
            }
        else:
            head_info = {
                "head_class": "None (Zero-Shot Centroid Latent Matching)",
                "total_trainable_params": 0,
                "layer_shapes": {},
                "architecture_repr": "Cosine similarity to class mean prototype"
            }

        # 2. Save metadata JSON locally in the experiment's folder
        metadata = {
            "experiment_name": experiment_name,
            "head_details": head_info,
            "hyperparameters": hyperparameters,
            "metrics": metrics,
            "num_classes": len(species_names),
            "species_list": species_names,
            "train_samples_count": len(train_samples),
            "test_samples_count": len(test_real)
        }
        meta_filepath = os.path.join(output_dir, "architecture_and_hyperparameters.json")
        with open(meta_filepath, "w") as f:
            json.dump(metadata, f, indent=2)

        # 3. Log to MLflow
        with mlflow.start_run(run_name=experiment_name):
            d_hash = self._get_dataset_hash(train_samples, test_real)
            mlflow.set_tag("dataset_version_hash", d_hash)
            mlflow.set_tag("experiment_name", experiment_name)
            mlflow.set_tag("head_name", head_info["head_class"])

            # Log class details
            mlflow.log_param("num_classes", len(species_names))
            mlflow.log_text("\n".join(species_names), "metadata/species_list.txt")

            # Log dataset inputs
            train_df = pd.DataFrame([{"path": s["path"], "species": s["species"]} for s in train_samples])
            test_df = pd.DataFrame([{"path": s["path"], "species": s["species"]} for s in test_real])
            mlflow.log_input(from_pandas(train_df, name="train_split", targets="species"), context="training")
            mlflow.log_input(from_pandas(test_df, name="test_split", targets="species"), context="testing")

            # Log parameters, shapes, and metrics
            mlflow.log_params(hyperparameters)
            mlflow.log_param("trainable_params", head_info["total_trainable_params"])
            mlflow.log_metrics(metrics)

            # Upload the entire output folder as MLflow artifacts
            mlflow.log_artifacts(output_dir)

        print(f"[Tracker] Saved metadata to: {meta_filepath}")
        print(f"[Tracker] Logged run '{experiment_name}' to central MLflow.")