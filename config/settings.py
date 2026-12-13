import os
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WORKSPACE = os.path.dirname(_REPO_ROOT)

BASE_PATH = os.environ.get("SPIDEX_DATA", os.path.join(_WORKSPACE, "spidex-dataset"))
REPORTS_ROOT = os.environ.get("SPIDEX_REPORTS", os.path.join(_WORKSPACE, "spidex-reports"))
MLFLOW_TRACKING_DIR = os.environ.get("SPIDEX_MLFLOW", os.path.join(_WORKSPACE, "spidex-mlflow"))
MLFLOW_EXPERIMENT_NAME = "Spider_Classification_Benchmark"

SEED = 42
GAIN_THRESHOLD = 0.1
TEMPERATURE = 0.07  # Temperature scaling used in latent runners
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"