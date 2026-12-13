import os
import json
import time
import hashlib
from pathlib import Path
import pandas as pd
import torch.nn as nn
import mlflow
import mlflow.data
from mlflow.data.pandas_dataset import from_pandas

from config.settings import MLFLOW_TRACKING_DIR
from utils.dataset import class_split_rows, write_class_split_counts

class SpidexTracker:
    def __init__(self, experiment_name: str):
        Path(MLFLOW_TRACKING_DIR).mkdir(parents=True, exist_ok=True)
        db_path = os.path.join(MLFLOW_TRACKING_DIR, "mlflow.db")
        mlflow.set_tracking_uri(f"sqlite:///{db_path}")
        mlflow.set_experiment(experiment_name)

    @staticmethod
    def _get_dataset_hash(train_samples, val_real, test_real):
        all_paths = sorted(
            [s["path"] for s in train_samples]
            + [s["path"] for s in val_real]
            + [s["path"] for s in test_real]
        )
        return hashlib.sha256("".join(all_paths).encode("utf-8")).hexdigest()[:12]

    def log_experiment(
        self,
        run_name: str,
        hyperparameters: dict,
        metrics: dict,
        species_names: list,
        train_samples: list,
        val_real: list,
        test_real: list,
        output_dir: str,
        head_module: nn.Module = None,
        epoch_metrics: dict = None
    ):
        os.makedirs(output_dir, exist_ok=True)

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

        split_rows = class_split_rows(train_samples, val_real, test_real, species_names)
        write_class_split_counts(split_rows, os.path.join(output_dir, "class_split_counts.csv"))
        metadata = {
            "run_name": run_name,
            "head_details": head_info,
            "hyperparameters": hyperparameters,
            "metrics": metrics,
            "num_classes": len(species_names),
            "species_list": species_names,
            "class_split_counts": split_rows,
            "train_samples_count": len(train_samples),
            "val_samples_count": len(val_real),
            "test_samples_count": len(test_real)
        }
        
        meta_filepath = os.path.join(output_dir, "architecture_and_hyperparameters.json")
        with open(meta_filepath, "w") as f:
            json.dump(metadata, f, indent=2)

        def _log_run():
            with mlflow.start_run(run_name=run_name):
                d_hash = self._get_dataset_hash(train_samples, val_real, test_real)
                mlflow.set_tag("dataset_version_hash", d_hash)
                mlflow.set_tag("head_name", head_info["head_class"])

                mlflow.log_param("num_classes", len(species_names))
                mlflow.log_text("\n".join(species_names), "metadata/species_list.txt")

                train_df = pd.DataFrame([{"path": s["path"], "species": s["species"]} for s in train_samples])
                val_df = pd.DataFrame([{"path": s["path"], "species": s["species"]} for s in val_real])
                test_df = pd.DataFrame([{"path": s["path"], "species": s["species"]} for s in test_real])
                mlflow.log_input(from_pandas(train_df, name="train_split", targets="species"), context="training")
                mlflow.log_input(from_pandas(val_df, name="val_split", targets="species"), context="validation")
                mlflow.log_input(from_pandas(test_df, name="test_split", targets="species"), context="testing")

                mlflow.log_params(hyperparameters)
                mlflow.log_param("trainable_params", head_info["total_trainable_params"])
                mlflow.log_metrics(metrics)

                if epoch_metrics:
                    for metric_name, values in epoch_metrics.items():
                        for step, val in enumerate(values):
                            mlflow.log_metric(metric_name, val, step=step)

                mlflow.log_artifacts(output_dir)

        for attempt in range(30):
            try:
                _log_run()
                break
            except Exception as exc:
                if "locked" not in str(exc).lower() or attempt == 29:
                    raise
                time.sleep(2)

        print(f"[Tracker] Saved metadata to: {meta_filepath}")
        print(f"[Tracker] Logged run '{run_name}' to central MLflow.")