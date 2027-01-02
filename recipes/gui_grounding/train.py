"""Fine-tune Qwen4-35B-A3B on the GUI-grounding data with NexCloud managed SFT (full or LoRA).

Steps: upload train.jsonl with its screenshots -> jobs.estimate (free: tokens, steps, settings, warnings, cost) ->
STOP unless --yes -> jobs.create -> wait until the trained model can be served by evaluate.py.
Steps = floor(9,241 / 64) = 144 per epoch, 432 for 3 epochs.

Defaults are the settings behind README.md: 3 epochs, batch 64, seed 42, cosine schedule, warmup 0.03, weight decay
0.1, gradient clipping at 1.0, image_tokens 2048 (screenshots read at up to 2,048 image tokens, the size data.py
resizes them to); full LR 1e-5, LoRA LR 2e-4 (rank 32, alpha 64).

  python recipes/gui_grounding/train.py --method full --print-params  # offline: the settings sent to NexCloud
  python recipes/gui_grounding/train.py --method full                 # estimate only
  python recipes/gui_grounding/train.py --method full --yes           # PAID ($24.84): create, wait, print the job id
  python recipes/gui_grounding/train.py --method lora --yes
  python recipes/gui_grounding/train.py --job job_...                 # wait again for a job created earlier
Re-running the same command reuses the uploaded dataset and returns the same job.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MODEL = "qwen4-35b-a3b"
DEFAULT_LR = {"full": 1e-5, "lora": 2e-4}
COMMON = {"batch_size": 64, "lr_scheduler_type": "cosine", "warmup_ratio": 0.03, "weight_decay": 0.1,
          "max_grad_norm": 1.0, "seed": 42, "image_tokens": 2048}
LORA = {"lora_rank": 32, "lora_alpha": 64}


def build_params(method: str, lr: float | None = None, epochs: int = 3) -> dict:
    p = dict(COMMON, train_type=method, learning_rate=DEFAULT_LR[method] if lr is None else lr,
             num_train_epochs=epochs)
    if method == "lora":
        p.update(LORA)
    return p


def file_sha(path: Path) -> str:
    """Hash of the JSONL and of every image it names."""
    h = hashlib.sha256(path.read_bytes())
    media = set()
    for line in path.open(encoding="utf-8"):
        for msg in json.loads(line)["messages"] if line.strip() else []:
            if isinstance(msg["content"], list):
                media.update(p["image"] for p in msg["content"] if p["type"] == "image")
    for name in sorted(media):
        h.update(name.encode() + hashlib.sha256((path.parent / name).read_bytes()).digest())
    return h.hexdigest()[:12]


def upload(client, path: Path):
    """Upload the JSONL and its screenshots (about 2.1 GB); a ready dataset of the same file is reused."""
    name = f"{path.name} sha256:{file_sha(path)}"
    for ds in client.datasets.list():
        if ds.name == name and ds.state == "ready":
            print(f"reusing dataset {ds.id} ({name})")
            return ds
    print(f"uploading {path} and its screenshots ...", flush=True)
    ds = client.datasets.wait(client.datasets.upload(path, name=name).id)
    if ds.state != "ready":
        sys.exit(f"dataset {ds.id} is {ds.state}: {ds.errors[:3]}")
    return ds


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Qwen4-35B-A3B on GUI grounding with NexCloud (full or LoRA).")
    ap.add_argument("--method", choices=("full", "lora"), default="full")
    ap.add_argument("--train-file", default="recipes/gui_grounding/data/gui/train.jsonl")
    ap.add_argument("--lr", type=float, help="default: full 1e-5, lora 2e-4")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--yes", action="store_true", help="PAID: create the job after the estimate")
    ap.add_argument("--job", help="only wait (again) for this existing job")
    ap.add_argument("--print-params", action="store_true", help="offline: print the job settings and exit")
    a = ap.parse_args()
    params = build_params(a.method, a.lr, a.epochs)
    if a.print_params:
        print(json.dumps({"model": MODEL, "params": params}, indent=1))
        return

    from nexcloud import NexCloud
    client = NexCloud()
    job_id = a.job
    if not job_id:
        ds = upload(client, Path(a.train_file))
        e = client.jobs.estimate(model=MODEL, dataset_id=ds.id, params=params)
        print(json.dumps({"dataset": ds.id, "tokens": e.tokens, "steps": e.steps,
                          "hold_usd": None if e.credits is None else e.credits / 100, "enough_balance": e.enough,
                          "truncated_samples": e.truncated_samples, "warnings": e.warnings, "params": e.params}, indent=1))
        if e.truncated_samples or e.warnings or not e.enough:
            sys.exit("refusing: truncated samples, warnings or too little balance (see above)")
        if not a.yes:
            print("estimate only (free). Add --yes to create this job.")
            return
        name = f"gui {a.method} lr={params['learning_rate']:g} {a.epochs}ep"
        key = hashlib.sha256(json.dumps([ds.id, params, name], sort_keys=True).encode()).hexdigest()[:32]
        job_id = client.jobs.create(model=MODEL, dataset_id=ds.id, params=params, name=name,
                                    tags=["gui_grounding"], idempotency_key=key).id
        print(f"job {job_id}; it keeps running if this script stops "
              f"(wait again: python recipes/gui_grounding/train.py --job {job_id})", flush=True)
    job = client.jobs.wait(job_id, poll_interval=60)
    if job.state != "succeeded":
        sys.exit(f"{job.id}: {job.state} {job.error or ''}")
    client.jobs.wait_checkpoint(job.id)
    bill = client.jobs.billing(job.id)
    print(json.dumps({"job_id": job.id, "tokens_charged": bill.tokens_charged,
                      "charge_usd": bill.charged_credits / 100}, indent=1))


if __name__ == "__main__":
    main()
