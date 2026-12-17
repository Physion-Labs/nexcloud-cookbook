"""Fine-tune Qwen3.8-27B on the 16-frame Perception Test questions with NexCloud managed SFT (full or LoRA).

Steps: upload the training file with its frames (one bundle) -> jobs.estimate (free: tokens, steps, settings,
warnings, cost) -> STOP unless --yes -> jobs.create -> wait until the trained model can be served by evaluate.py.

Defaults are the settings behind README.md: 3 epochs over 7,392 questions, batch 64 (348 steps), seed 42,
max_seq_len 32,768, no gradient clipping (max_grad_norm 0); full LR 1e-5, LoRA LR 4e-4 (NexCloud's default rank 32,
alpha 64). Schedule, warmup and weight decay are NexCloud's defaults.

  python recipes/multimodal_videoqa/train.py --method full --print-params  # offline: the settings sent to NexCloud
  python recipes/multimodal_videoqa/train.py --method full                 # estimate only
  python recipes/multimodal_videoqa/train.py --method full --yes           # PAID ($80.24): create, wait, print job id
  python recipes/multimodal_videoqa/train.py --method lora --yes
  python recipes/multimodal_videoqa/train.py --job job_...                 # wait again for a job created earlier
Re-running the same command reuses the uploaded dataset and returns the same job.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MODEL = "qwen3.8-27b"
LAYOUT = "1x8-h100"
DEFAULT_LR = {"full": 1e-5, "lora": 4e-4}
LORA_DEFAULTS = {"lora_rank": 32, "lora_alpha": 64}  # not sent; refused if the server echoes other values
DATA = "recipes/multimodal_videoqa/data"


def build_params(method: str, lr: float | None = None, epochs: int = 3, max_grad_norm: float = 0.0) -> dict:
    return {"batch_size": 64, "seed": 42, "max_seq_len": 32768, "train_type": method,
            "learning_rate": DEFAULT_LR[method] if lr is None else lr, "num_train_epochs": epochs,
            "max_grad_norm": max_grad_norm}


def file_hash(path: Path) -> str:
    """Hash of the JSONL and of every frame it names, so changed frames give a new dataset."""
    h = hashlib.sha256(path.read_bytes())
    frames = sorted({p["image"] for line in path.open(encoding="utf-8") if line.strip()
                     for p in json.loads(line)["messages"][0]["content"] if p["type"] == "image"})
    for name in frames:
        h.update(name.encode() + hashlib.sha256((path.parent / name).read_bytes()).digest())
    return h.hexdigest()[:12]


def upload(client, path: Path):
    """Upload a JSONL file with its frames; a ready dataset of the same file and frames is reused."""
    name = f"{path.name} sha256:{file_hash(path)}"
    for ds in client.datasets.list():
        if ds.name == name and ds.state == "ready":
            print(f"reusing dataset {ds.id} ({name})")
            return ds
    print(f"uploading {path} and its frames ...", flush=True)
    ds = client.datasets.wait(client.datasets.upload(path, name=name).id, timeout=7200)
    if ds.state != "ready":
        sys.exit(f"dataset {ds.id} is {ds.state}: {ds.errors[:3]}")
    return ds


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Qwen3.8-27B on video frames with NexCloud (full or LoRA).")
    ap.add_argument("--method", choices=("full", "lora"), default="full")
    ap.add_argument("--train-file", default=f"{DATA}/train_16f.jsonl")
    ap.add_argument("--lr", type=float, help="default: full 1e-5, lora 4e-4")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-grad-norm", type=float, default=0.0, help="gradient clipping; 0 = none (our runs)")
    ap.add_argument("--yes", action="store_true", help="PAID: create the job after the estimate")
    ap.add_argument("--job", help="only wait (again) for this existing job")
    ap.add_argument("--print-params", action="store_true", help="offline: print the job settings and exit")
    a = ap.parse_args()
    params = build_params(a.method, a.lr, a.epochs, a.max_grad_norm)
    if a.print_params:
        print(json.dumps({"model": MODEL, "layout": LAYOUT, "params": params}, indent=1))
        return

    from nextron_cloud import NexTron
    client = NexTron()
    job_id = a.job
    if not job_id:
        train = upload(client, Path(a.train_file))
        e = client.jobs.estimate(model=MODEL, dataset_id=train.id, layout=LAYOUT, params=params)
        echo = e.params or {}
        changed = {k: (v, echo.get(k)) for k, v in params.items() if echo.get(k) != v}
        if a.method == "lora":
            changed |= {k: (v, echo[k]) for k, v in LORA_DEFAULTS.items() if k in echo and echo[k] != v}
        print(json.dumps({"dataset": train.id, "tokens": e.tokens, "steps": e.steps,
                          "hold_usd": None if e.credits is None else e.credits / 100, "enough_balance": e.enough,
                          "truncated_samples": e.truncated_samples, "warnings": e.warnings, "params": e.params},
                         indent=1))
        if changed or e.warnings or e.truncated_samples or not e.enough:
            sys.exit(f"refusing: settings changed by the server {changed}, warnings, truncated samples "
                     f"{e.truncated_samples} or too little balance (see above)")
        if not a.yes:
            print("estimate only (free). Add --yes to create this job.")
            return
        name = f"videoqa {a.method} lr={params['learning_rate']:g} {a.epochs}ep"
        key = hashlib.sha256(json.dumps([train.id, params, name], sort_keys=True).encode()).hexdigest()[:32]
        job_id = client.jobs.create(model=MODEL, dataset_id=train.id, layout=LAYOUT, params=params, name=name,
                                    tags=["multimodal_videoqa"], idempotency_key=key).id
        print(f"job {job_id}; it keeps running if this script stops "
              f"(wait again: python recipes/multimodal_videoqa/train.py --job {job_id})", flush=True)
    job = client.jobs.wait(job_id, poll_interval=60)
    if job.state != "succeeded":
        sys.exit(f"{job.id}: {job.state} {job.error or ''}")
    client.jobs.wait_checkpoint(job.id)
    bill = client.jobs.billing(job.id)
    print(json.dumps({"job_id": job.id, "tokens_charged": bill.tokens_charged,
                      "charge_usd": bill.charged_credits / 100}, indent=1))


if __name__ == "__main__":
    main()
