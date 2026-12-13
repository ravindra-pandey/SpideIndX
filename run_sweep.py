"""Run the 75-command 518px sweep on one GPU.

One process fills each feature cache. Later commands for that backbone wait,
then train at the same time. Training batch size stays 16. Only the frozen
forward pass uses a larger batch, so the saved vectors match a batch of 16.

From the repo directory:

    python run_sweep.py
    python run_sweep.py --dry-run
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
WORKSPACE = REPO_ROOT.parent
DATA_ROOT = WORKSPACE / "spidex-dataset"
REPORTS_ROOT = WORKSPACE / "spidex-reports"
MLFLOW_ROOT = WORKSPACE / "spidex-mlflow"
LOG_ROOT = REPORTS_ROOT / "sweep_logs"

MEMORY_BUDGET_GB = 72
HEAD_GB = 4
MAX_CONCURRENT = 12

MODELS = ["swin", "regnet", "convnext", "dinov2", "openclip", "convnextv2"]
HIDDEN_DIMS = [64, 128, 256, 512, 1024]
HEADS = ["habitus", "cosine", "multidropout"]
FUSIONS = ["concat", "add", "gated"]

EXTRACT_BATCH = {
    "dinov2": 40,
    "openclip": 24,
    "convnextv2": 16,
    "convnext": 64,
    "swin": 64,
    "regnet": 48,
}
EXTRACT_GB = {
    "dinov2": 46,
    "openclip": 40,
    "convnextv2": 60,
    "convnext": 18,
    "swin": 18,
    "regnet": 24,
}


@dataclass
class Job:
    job_id: str
    argv: list
    needs: list = field(default_factory=list)
    memory_gb: int = HEAD_GB


def build_jobs() -> list:
    jobs = {}

    def add(job_id, argv, needs, memory_gb):
        jobs[job_id] = Job(job_id, argv, needs, memory_gb)

    def python(script, args):
        return [sys.executable, str(REPO_ROOT / "experiments" / script), *args]

    for model in MODELS:
        batch = str(EXTRACT_BATCH[model])
        latent_id = f"latent-{model}"
        add(
            latent_id,
            python("exp_01_latent.py", [
                "--model", model,
                "--input_size", "518",
                "--extract_batch_size", batch,
                "--exp_name", "01_Latent_Prototypes_518px",
            ]),
            [],
            EXTRACT_GB[model],
        )
        for hidden in HIDDEN_DIMS:
            add(
                f"mlp-{model}-{hidden}",
                python("exp_02_train_mlp.py", [
                    "--model", model,
                    "--hidden_dim", str(hidden),
                    "--input_size", "518",
                    "--extract_batch_size", batch,
                    "--exp_name", "02_Supervised_MLP_518px",
                ]),
                [latent_id],
                HEAD_GB,
            )
        for head in HEADS:
            add(
                f"head-{model}-{head}",
                python("exp_03_train_heads.py", [
                    "--model", model,
                    "--head", head,
                    "--input_size", "518",
                    "--extract_batch_size", batch,
                    "--exp_name", "02_Supervised_Heads_518px",
                ]),
                [latent_id],
                HEAD_GB,
            )
        for mode in FUSIONS:
            add(
                f"contour-{model}-{mode}",
                python("exp_04_train_contour_mlp.py", [
                    "--model", model,
                    "--fusion_mode", mode,
                    "--input_size", "518",
                    "--extract_batch_size", batch,
                    "--exp_name", "04_Contour_Fusion_518px",
                ]),
                [latent_id] if mode == "concat" else [latent_id, f"contour-{model}-concat"],
                EXTRACT_GB[model] if mode == "concat" else HEAD_GB,
            )

    ensemble_needs = ["latent-dinov2", "latent-openclip"]
    ensemble_common = ["--input_size", "518", "--exp_name", "03_Ensembles_518px"]
    add(
        "ensemble-probe",
        python("exp_01_train_ensemble_dinov2_openclip.py", [
            *ensemble_common,
            "--extract_batch_size", "32",
        ]),
        ensemble_needs,
        HEAD_GB,
    )
    add(
        "ensemble-mlp",
        python("exp_02_ensemble_dinov2_openclip_train_both.py", [
            *ensemble_common,
            "--extract_batch_size", "32",
        ]),
        ensemble_needs,
        HEAD_GB,
    )
    add(
        "ensemble-habitus",
        python("exp_05_ensemble_habitus_openclip.py", [
            *ensemble_common,
            "--extract_batch_size", "32",
        ]),
        ensemble_needs,
        HEAD_GB,
    )

    return list(jobs.values())


def environment() -> dict:
    env = os.environ.copy()
    env["SPIDEX_DATA"] = str(DATA_ROOT)
    env["SPIDEX_REPORTS"] = str(REPORTS_ROOT)
    env["SPIDEX_MLFLOW"] = str(MLFLOW_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def start_job(job: Job):
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = LOG_ROOT / f"{job.job_id}.log"
    handle = open(log_path, "w", encoding="utf-8")
    process = subprocess.Popen(
        job.argv,
        cwd=REPO_ROOT,
        env=environment(),
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return process, handle, log_path


def stop_process(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except OSError:
        process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            process.kill()


def run(jobs: list) -> int:
    if not (DATA_ROOT / "original_dataset").is_dir():
        print(f"Dataset not found: {DATA_ROOT / 'original_dataset'}")
        return 1
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    MLFLOW_ROOT.mkdir(parents=True, exist_ok=True)

    pending = {job.job_id: job for job in jobs}
    running = {}
    finished = {}
    failed_ids = set()

    augmented = DATA_ROOT / "augmented_dataset" / "original_augmented_dataset"
    if not augmented.is_dir():
        print("No augmented images found. Training will use the real train photos only.")
        print("Create them first with: python augment_data.py")
    print(f"Jobs: {len(jobs)}. Memory budget: {MEMORY_BUDGET_GB} GB. Logs: {LOG_ROOT}")
    for job in list(pending.values()):
        if (LOG_ROOT / f"{job.job_id}.ok").is_file():
            pending.pop(job.job_id)
            finished[job.job_id] = 0
            print(f"already done {job.job_id}")

    def running_memory():
        return sum(item["memory_gb"] for item in running.values())

    try:
        while pending or running:
            for job_id, item in list(running.items()):
                return_code = item["process"].poll()
                if return_code is None:
                    continue
                item["log"].close()
                finished[job_id] = return_code
                del running[job_id]
                state = "ok" if return_code == 0 else f"FAILED ({return_code})"
                print(f"[{len(finished)}/{len(jobs)}] {job_id} {state}  log={item['log_path'].name}")
                if return_code == 0:
                    (LOG_ROOT / f"{job_id}.ok").write_text("ok\n", encoding="utf-8")
                else:
                    failed_ids.add(job_id)

            used = running_memory()
            ready = sorted(pending.values(), key=lambda job: job.memory_gb, reverse=True)
            for job in ready:
                if len(running) >= MAX_CONCURRENT:
                    break
                unmet = [need for need in job.needs if need not in finished]
                if unmet:
                    continue
                blocked = [need for need in job.needs if need in failed_ids or finished.get(need, 0) != 0]
                if blocked:
                    pending.pop(job.job_id)
                    finished[job.job_id] = -1
                    failed_ids.add(job.job_id)
                    print(f"skipped {job.job_id} because {', '.join(blocked)} failed")
                    continue
                if used + job.memory_gb > MEMORY_BUDGET_GB:
                    continue
                process, handle, log_path = start_job(job)
                running[job.job_id] = {
                    "process": process,
                    "log": handle,
                    "log_path": log_path,
                    "memory_gb": job.memory_gb,
                }
                pending.pop(job.job_id)
                used += job.memory_gb
                print(f"start {job.job_id}  ~{job.memory_gb} GB  ({len(running)} running, {used} GB reserved)")

            time.sleep(5)
    finally:
        for item in running.values():
            stop_process(item["process"])
            item["log"].close()

    failed = [job_id for job_id, code in finished.items() if code != 0]
    print(f"\nFinished {len(finished) - len(failed)}/{len(jobs)}.")
    if failed:
        print("Failed or skipped:")
        for job_id in failed:
            print(f"  {job_id}  {LOG_ROOT / (job_id + '.log')}")
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    jobs = build_jobs()
    if args.dry_run:
        for job in jobs:
            needs = ",".join(job.needs) if job.needs else "-"
            print(f"{job.memory_gb:2d}GB  after [{needs}]\n    {job.job_id}\n    {' '.join(job.argv)}\n")
        print(f"{len(jobs)} jobs")
        return
    try:
        raise SystemExit(run(jobs))
    except KeyboardInterrupt:
        print("\nStopping running jobs...")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
