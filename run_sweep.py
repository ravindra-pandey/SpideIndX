"""Run the 75-command 518px sweep on one GPU.

One backbone is loaded at a time. Training jobs for backbones that already
have a feature cache run beside that pass and fill the rest of the card.
A job that crashes is tried once more. Other models keep going.

    conda activate spidex
    python run_sweep.py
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

# 96 GB card, with a few GB left for the other process already on the GPU.
MEMORY_BUDGET_GB = 88
HEAD_GB = 2
MAX_TRAIN = 10
MAX_TRAIN_DURING_EXTRACT = 6
MAX_ATTEMPTS = 2

MODELS = ["swin", "regnet", "convnext", "dinov2", "openclip", "convnextv2"]
HIDDEN_DIMS = [64, 128, 256, 512, 1024]
HEADS = ["habitus", "cosine", "multidropout"]
FUSIONS = ["concat", "add", "gated"]
# Missing caches are extracted before a second copy of a backbone is loaded.
EXTRACT_ORDER = ["openclip", "swin", "convnext", "dinov2", "regnet", "convnextv2"]

EXTRACT_BATCH = {
    "dinov2": 40,
    "openclip": 32,
    "convnextv2": 16,
    "convnext": 64,
    "swin": 64,
    "regnet": 48,
}
EXTRACT_GB = {
    "dinov2": 50,
    "openclip": 36,
    "convnextv2": 64,
    "convnext": 20,
    "swin": 20,
    "regnet": 28,
}


@dataclass
class Job:
    job_id: str
    argv: list
    needs: list = field(default_factory=list)
    memory_gb: int = HEAD_GB
    kind: str = "train"
    model: str = ""
    attempts: int = 0


def build_jobs() -> list:
    jobs = {}

    def add(job_id, argv, needs, memory_gb, kind, model):
        jobs[job_id] = Job(job_id, argv, needs, memory_gb, kind, model)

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
            "extract",
            model,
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
                "train",
                model,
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
                "train",
                model,
            )
        for mode in FUSIONS:
            first_contour = mode == "concat"
            add(
                f"contour-{model}-{mode}",
                python("exp_04_train_contour_mlp.py", [
                    "--model", model,
                    "--fusion_mode", mode,
                    "--input_size", "518",
                    "--extract_batch_size", batch,
                    "--exp_name", "04_Contour_Fusion_518px",
                ]),
                [latent_id] if first_contour else [latent_id, f"contour-{model}-concat"],
                EXTRACT_GB[model] if first_contour else HEAD_GB,
                "extract" if first_contour else "train",
                model,
            )

    ensemble_needs = ["latent-dinov2", "latent-openclip"]
    ensemble_common = ["--input_size", "518", "--exp_name", "03_Ensembles_518px"]
    for job_id, script in (
        ("ensemble-probe", "exp_01_train_ensemble_dinov2_openclip.py"),
        ("ensemble-mlp", "exp_02_ensemble_dinov2_openclip_train_both.py"),
        ("ensemble-habitus", "exp_05_ensemble_habitus_openclip.py"),
    ):
        add(
            job_id,
            python(script, [*ensemble_common, "--extract_batch_size", "32"]),
            ensemble_needs,
            HEAD_GB,
            "train",
            "ensemble",
        )

    return list(jobs.values())


def environment() -> dict:
    env = os.environ.copy()
    env["SPIDEX_DATA"] = str(DATA_ROOT)
    env["SPIDEX_REPORTS"] = str(REPORTS_ROOT)
    env["SPIDEX_MLFLOW"] = str(MLFLOW_ROOT)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def preflight() -> int:
    """Stop before launching jobs when this Python cannot train."""
    probe = (
        "import torch, torchvision, mlflow, open_clip, timm\n"
        "assert torch.cuda.is_available(), 'CUDA is not available to this Python'\n"
        "props = torch.cuda.get_device_properties(0)\n"
        "print(torch.cuda.get_device_name(0))\n"
        "print(round(props.total_memory / (1024 ** 3), 1))\n"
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
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if lines:
        print(f"GPU: {lines[0]}")
    print(f"Python: {sys.executable}")
    return 0


def failure_hint(log_path: Path) -> str:
    if not log_path.is_file():
        return "no output"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    markers = ("error", "exception", "traceback", "modulenotfound", "out of memory", "cuda")
    chosen = [line.strip() for line in lines if any(marker in line.lower() for marker in markers)]
    if chosen:
        return chosen[-1][:240]
    nonempty = [line.strip() for line in lines if line.strip()]
    if nonempty:
        return nonempty[-1][:240]
    return "no output"


def ran_out_of_memory(log_path: Path) -> bool:
    if not log_path.is_file():
        return False
    text = log_path.read_text(encoding="utf-8", errors="replace").lower()
    return "out of memory" in text


def shrink_extract_batch(job: Job):
    if "--extract_batch_size" not in job.argv:
        return
    index = job.argv.index("--extract_batch_size")
    current = int(job.argv[index + 1])
    reduced = max(4, current // 2)
    if reduced == current:
        return
    job.argv[index + 1] = str(reduced)
    job.memory_gb = max(HEAD_GB, job.memory_gb // 2)
    print(f"retry {job.job_id} with extract batch {reduced}")


def start_job(job: Job):
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = LOG_ROOT / f"{job.job_id}.log"
    mode = "a" if job.attempts else "w"
    handle = open(log_path, mode, encoding="utf-8")
    if job.attempts:
        handle.write(f"\n----- retry {job.attempts + 1} -----\n")
        handle.flush()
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
    if preflight() != 0:
        return 1
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    MLFLOW_ROOT.mkdir(parents=True, exist_ok=True)

    pending = {job.job_id: job for job in jobs}
    running = {}
    finished = {}
    failed_ids = set()
    hints = {}

    augmented = DATA_ROOT / "augmented_dataset" / "original_augmented_dataset"
    if not augmented.is_dir():
        print("No augmented images found. Training will use the real train photos only.")
        print("Create them first with: python augment_data.py")
    print(f"Jobs: {len(jobs)}. One backbone at a time. Memory budget: {MEMORY_BUDGET_GB} GB.")
    print(f"Logs: {LOG_ROOT}")
    for job in list(pending.values()):
        if (LOG_ROOT / f"{job.job_id}.ok").is_file():
            pending.pop(job.job_id)
            finished[job.job_id] = 0
            print(f"already done {job.job_id}")

    def running_memory():
        return sum(item["memory_gb"] for item in running.values())

    def launch(job: Job, used: int) -> int:
        process, handle, log_path = start_job(job)
        running[job.job_id] = {
            "process": process,
            "log": handle,
            "log_path": log_path,
            "memory_gb": job.memory_gb,
            "kind": job.kind,
        }
        pending.pop(job.job_id)
        used += job.memory_gb
        print(
            f"start {job.job_id}  {job.kind}  ~{job.memory_gb} GB"
            f"  ({len(running)} running, {used} GB reserved)"
        )
        return used

    try:
        while pending or running:
            for job_id, item in list(running.items()):
                return_code = item["process"].poll()
                if return_code is None:
                    continue
                item["log"].close()
                del running[job_id]
                if return_code == 0:
                    finished[job_id] = 0
                    (LOG_ROOT / f"{job_id}.ok").write_text("ok\n", encoding="utf-8")
                    print(f"[{len(finished)}/{len(jobs)}] {job_id} ok")
                    continue

                job = next(candidate for candidate in jobs if candidate.job_id == job_id)
                job.attempts += 1
                hint = failure_hint(item["log_path"])
                hints[job_id] = hint
                if job.attempts < MAX_ATTEMPTS:
                    if ran_out_of_memory(item["log_path"]):
                        shrink_extract_batch(job)
                    pending[job_id] = job
                    print(f"{job_id} failed ({return_code}): {hint}")
                    print(f"will retry {job_id} ({job.attempts + 1}/{MAX_ATTEMPTS})")
                    continue

                finished[job_id] = return_code
                failed_ids.add(job_id)
                print(f"[{len(finished)}/{len(jobs)}] {job_id} FAILED ({return_code}): {hint}")

            extract_running = any(item["kind"] == "extract" for item in running.values())
            train_running = sum(1 for item in running.values() if item["kind"] == "train")
            used = running_memory()

            ready = []
            for job in list(pending.values()):
                unmet = [need for need in job.needs if need not in finished]
                if unmet:
                    continue
                blocked = [need for need in job.needs if need in failed_ids]
                if blocked:
                    pending.pop(job.job_id)
                    finished[job.job_id] = -1
                    failed_ids.add(job.job_id)
                    print(f"skipped {job.job_id} because {', '.join(blocked)} failed")
                    continue
                ready.append(job)

            ready_extract = sorted(
                (job for job in ready if job.kind == "extract"),
                key=lambda job: (EXTRACT_ORDER.index(job.model) if job.model in EXTRACT_ORDER else 99, job.job_id),
            )
            reserve = 0 if extract_running or not ready_extract else ready_extract[0].memory_gb
            train_limit = MAX_TRAIN_DURING_EXTRACT if extract_running or ready_extract else MAX_TRAIN
            train_budget = MEMORY_BUDGET_GB - reserve

            for job in sorted((job for job in ready if job.kind == "train"), key=lambda job: job.job_id):
                if train_running >= train_limit:
                    break
                if used + job.memory_gb > train_budget:
                    continue
                used = launch(job, used)
                train_running += 1

            if not extract_running:
                for job in ready_extract:
                    if used + job.memory_gb > MEMORY_BUDGET_GB:
                        continue
                    launch(job, used)
                    break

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
            hint = hints.get(job_id)
            suffix = f"  {hint}" if hint else ""
            print(f"  {job_id}{suffix}")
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
            print(f"{job.kind:7} {job.memory_gb:2d}GB  after [{needs}]  {job.job_id}")
        print(f"{len(jobs)} jobs")
        return
    try:
        raise SystemExit(run(jobs))
    except KeyboardInterrupt:
        print("\nStopping running jobs...")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
