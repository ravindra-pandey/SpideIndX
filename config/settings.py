import os
import torch

BASE_PATH = os.environ.get("SPIDEX_DATA", "/content/spidex-dataset")
REPORTS_ROOT = os.environ.get("SPIDEX_REPORTS", "/content/drive/MyDrive/Spidex/spidex-reports")
MLFLOW_TRACKING_DIR = os.environ.get("SPIDEX_MLFLOW", "/content/drive/MyDrive/Spidex/mlflow")
MLFLOW_EXPERIMENT_NAME = "Spider_Classification_Benchmark"

SEED = 42
GAIN_THRESHOLD = 0.1
TEMPERATURE = 0.07  # Temperature scaling used in latent runners
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"