"""Run the 75-command 518px sweep one job at a time.

Each experiment is written to its own log as the output arrives, and a summary
is updated after every job. A failure is recorded and the next job starts.

    conda activate spidex
    python run_sweep.py
"""

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
WORKSPACE = REPO_ROOT.parent
DATA_ROOT = WORKSPACE / "spidex-dataset"
REPORTS_ROOT = WORKSPACE / "spidex-reports"
MLFLOW_ROOT = WORKSPACE / "spidex-mlflow"
LOG_ROOT = REPORTS_ROOT / "sweep_logs"
SUMMARY_PATH = LOG_ROOT / "summary.txt"

MODELS = ["swin", "regnet", "convnext", "dinov2", "openclip", "convnextv2"]
HIDDEN_DIMS = [64, 128, 256, 512, 1024]
HEADS = ["habitus", "cosine", "multidropout"]
FUSIONS = ["concat", "add", "gated"]

EXTRACT_BATCH = {
    "dinov2": 40,
    "openclip": 32,
    "convnextv2": 16,
    "convnext": 64,
    "swin": 64,
    "regnet": 48,
}


@dataclass
class Job:
    job_id: str
    argv: list


def build_jobs() -> list:
    jobs = []

    def python(script, args):
        return [sys.executable, "-u", str(REPO_ROOT / "experiments" / script), *args]

    def add(job_id, script, args):
        jobs.append(Job(job_id, python(script, args)))

    for model in MODELS:
        batch = str(EXTRACT_BATCH[model])
        add(
            f"latent-{model}",
            "exp_01_latent.py",
            ["--model", model, "--input_size", "518", "--extract_batch_size", batch,
             "--exp_name", "01_Latent_Prototypes_518px"],
        )
        for hidden in HIDDEN_DIMS:
            add(
                f"mlp-{model}-{hidden}",
                "exp_02_train_mlp.py",
                ["--model", model, "--hidden_dim", str(hidden), "--input_size", "518",
                 "--extract_batch_size", batch, "--exp_name", "02_Supervised_MLP_518px"],
            )
        for head in HEADS:
            add(
                f"head-{model}-{head}",
                "exp_03_train_heads.py",
                ["--model", model, "--head", head, "--input_size", "518",
                 "--extract_batch_size", batch, "--exp_name", "02_Supervised_Heads_518px"],
            )
        for mode in FUSIONS:
            add(
                f"contour-{model}-{mode}",
                "exp_04_train_contour_mlp.py",
                ["--model", model, "--fusion_mode", mode, "--input_size", "518",
                 "--extract_batch_size", batch, "--exp_name", "04_Contour_Fusion_518px"],
            )

    ensemble_common = ["--input_size", "518", "--extract_batch_size", "32", "--exp_name", "03_Ensembles_518px"]
    add("ensemble-probe", "exp_01_train_ensemble_dinov2_openclip.py", ensemble_common)
    add("ensemble-mlp", "exp_02_ensemble_dinov2_openclip_train_both.py", ensemble_common)
    add("ensemble-habitus", "exp_05_ensemble_habitus_openclip.py", ensemble_common)
    return jobs


def environment() -> dict:
    env = os.environ.copy()
    env["SPIDEX_DATA"] = str(DATA_ROOT)
    env["SPIDEX_REPORTS"] = str(REPORTS_ROOT)
    env["SPIDEX_MLFLOW"] = str(MLFLOW_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def preflight() -> int:
    probe = (
        "import torch, torchvision, mlflow, open_clip, timm\n"
        "assert torch.cuda.is_available(), 'CUDA is not available to this Python'\n"
        "print(torch.cuda.get_device_name(0))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "import failed").strip()
        print(f"This Python cannot run the sweep:\n{sys.executable}")
        print(detail)
        print("Activate the training environment first: conda activate spidex")
        return 1
    name = result.stdout.strip().splitlines()
    print(f"GPU: {name[-1] if name else 'cuda'}")
    print(f"Python: {sys.executable}")
    return 0


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def write_summary(rows: list):
    done = sum(1 for row in rows if row["code"] == 0)
    failed = len(rows) - done
    lines = [
        f"updated {stamp()}",
        f"completed {done}, failed {failed}, recorded {len(rows)}",
        "",
    ]
    for row in rows:
        state = "ok" if row["code"] == 0 else f"FAILED {row['code']}"
        lines.append(f"{row['id']}\t{state}\t{row['seconds']}s\t{row['log']}")
    SUMMARY_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_one(job: Job, index: int, total: int) -> dict:
    log_path = LOG_ROOT / f"{job.job_id}.log"
    command = " ".join(job.argv)
    print(f"\n[{index}/{total}] {job.job_id}", flush=True)
    print(f"log {log_path}", flush=True)
    started = time.time()
    with open(log_path, "w", encoding="utf-8") as handle:
        handle.write(f"job {job.job_id}\n")
        handle.write(f"started {stamp()}\n")
        handle.write(f"command {command}\n\n")
        handle.flush()
        process = subprocess.Popen(
            job.argv,
            cwd=REPO_ROOT,
            env=environment(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            print(line, end="", flush=True)
        return_code = process.wait()
        seconds = int(time.time() - started)
        handle.write(f"\nfinished {stamp()}\n")
        handle.write(f"exit {return_code}\n")
        handle.write(f"seconds {seconds}\n")
        handle.flush()
    state = "ok" if return_code == 0 else f"FAILED ({return_code})"
    print(f"[{index}/{total}] {job.job_id} {state} after {seconds}s", flush=True)
    return {"id": job.job_id, "code": return_code, "seconds": seconds, "log": str(log_path)}


def run(jobs: list) -> int:
    if not (DATA_ROOT / "original_dataset").is_dir():
        print(f"Dataset not found: {DATA_ROOT / 'original_dataset'}")
        return 1
    if preflight() != 0:
        return 1
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    MLFLOW_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    if not (DATA_ROOT / "augmented_dataset" / "original_augmented_dataset").is_dir():
        print("No augmented images found. Training will use the real train photos only.")

    print(f"Jobs: {len(jobs)}, one at a time.")
    print(f"Reports: {REPORTS_ROOT}")
    print(f"Summary: {SUMMARY_PATH}")
    rows = []
    for index, job in enumerate(jobs, start=1):
        row = run_one(job, index, len(jobs))
        rows.append(row)
        write_summary(rows)

    done = sum(1 for row in rows if row["code"] == 0)
    print(f"\nFinished {done}/{len(jobs)}. Summary: {SUMMARY_PATH}")
    if done != len(jobs):
        print("Failed:")
        for row in rows:
            if row["code"] != 0:
                print(f"  {row['id']}  {row['log']}")
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = build_jobs()
    if args.dry_run:
        for index, job in enumerate(jobs, start=1):
            print(f"[{index:02d}] {job.job_id}\n    {' '.join(job.argv)}\n")
        print(f"{len(jobs)} jobs")
        return
    try:
        raise SystemExit(run(jobs))
    except KeyboardInterrupt:
        print("\nStopped. The job that was running is closed. Start again to run the full list.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
