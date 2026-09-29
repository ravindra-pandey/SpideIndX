import os
import torch

BASE_PATH = "/content/spidex-dataset"
REPORTS_ROOT = "/content/drive/MyDrive/Spidex/spidex-reports"
MLFLOW_TRACKING_DIR = "/content/drive/MyDrive/Spidex/mlflow"
MLFLOW_EXPERIMENT_NAME = "Spider_Classification_Benchmark"

SEED = 42
GAIN_THRESHOLD = 0.1
TEMPERATURE = 0.07  # Temperature scaling used in latent runners
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"