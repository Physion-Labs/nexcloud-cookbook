"""Fine-tune Qwen3.8-27B on reaction prediction with NexCloud managed SFT (full or LoRA).

Steps: upload the training and validation files -> jobs.estimate (free: tokens, steps, settings, warnings, cost) ->
STOP unless --yes -> jobs.create -> wait until the trained model can be served by evaluate.py.

Defaults are the settings behind README.md: 1 epoch over 1,912,965 rows, batch 512, seed 42, cosine schedule, warmup
0.03, weight decay 0.1, gradient clipping at 1.0, max_seq_len 65,536, validation loss every 374 steps on
sft_val_1k.jsonl; full LR 2e-5, LoRA LR 2e-4 (NexCloud's default rank 32, alpha 64).

  python recipes/reaction_prediction/train.py --method full --print-params  # offline: the settings sent to NexCloud
  python recipes/reaction_prediction/train.py --method full                 # estimate only
  python recipes/reaction_prediction/train.py --method full --yes           # PAID ($253.39): create, wait, print job id
  python recipes/reaction_prediction/train.py --method lora --yes
  python recipes/reaction_prediction/train.py --job job_...                 # wait again for a job created earlier
Re-running the same command reuses the uploaded datasets and returns the same job.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MODEL = "qwen3.8-27b"
LAYOUT = "1x8-h100"
DEFAULT_LR = {"full": 2e-5, "lora": 2e-4}
COMMON = {"batch_size": 512, "lr_scheduler_type": "cosine", "warmup_ratio": 0.03, "weight_decay": 0.1,
          "max_grad_norm": 1.0, "seed": 42, "max_seq_len": 65536, "eval_steps": 374}
ALLOWED_WARNINGS = {"FEW_TOKENS_PER_GPU"}            # short samples: expected for this data
DATA = "recipes/reaction_prediction/data"


def build_params(method: str, lr: float | None = None, epochs: int = 1, max_grad_norm: float = 1.0) -> dict:
    return dict(COMMON, train_type=method, learning_rate=DEFAULT_LR[method] if lr is None else lr,
                num_train_epochs=epochs, max_grad_norm=max_grad_norm)


def upload(client, path: Path):
    """Upload a JSONL file; a ready dataset of the same file (same sha256) is reused."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    name = f"{path.name} sha256:{h.hexdigest()[:12]}"
    for ds in client.datasets.list():
        if ds.name == name and ds.state == "ready":
            print(f"reusing dataset {ds.id} ({name})")
            return ds
    print(f"uploading {path} ...", flush=True)
    ds = client.datasets.wait(client.datasets.upload(path, name=name).id, timeout=7200)
    if ds.state != "ready":
        sys.exit(f"dataset {ds.id} is {ds.state}: {ds.errors[:3]}")
    return ds


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Qwen3.8-27B on reaction prediction with NexCloud (full or LoRA).")
    ap.add_argument("--method", choices=("full", "lora"), default="full")
    ap.add_argument("--model", default=MODEL, help="default qwen3.8-27b; also gemma-4-26b-a4b (give --lr)")
    ap.add_argument("--train-file", default=f"{DATA}/sft_train_full.jsonl")
    ap.add_argument("--val-file", default=f"{DATA}/sft_val_1k.jsonl")
    ap.add_argument("--lr", type=float, help="default: full 2e-5, lora 2e-4")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0, help="0 = no gradient clipping")
    ap.add_argument("--eval-steps", type=int, default=374, help="steps between validation passes")
    ap.add_argument("--yes", action="store_true", help="PAID: create the job after the estimate")
    ap.add_argument("--job", help="only wait (again) for this existing job")
    ap.add_argument("--print-params", action="store_true", help="offline: print the job settings and exit")
    a = ap.parse_args()
    params = build_params(a.method, a.lr, a.epochs, a.max_grad_norm)
    params["eval_steps"] = a.eval_steps
    if a.print_params:
        print(json.dumps({"model": a.model, "layout": LAYOUT, "params": params}, indent=1))
        return

    from nextron_cloud import NexTron
    client = NexTron()
    job_id = a.job
    if not job_id:
        train, val = upload(client, Path(a.train_file)), upload(client, Path(a.val_file))
        params["val_dataset_id"] = val.id
        e = client.jobs.estimate(model=a.model, dataset_id=train.id, layout=LAYOUT, params=params)
        changed = {k: (v, (e.params or {}).get(k)) for k, v in params.items() if (e.params or {}).get(k) != v}
        warnings = {w.get("code") for w in e.warnings or []} - ALLOWED_WARNINGS
        print(json.dumps({"dataset": train.id, "val_dataset": val.id, "tokens": e.tokens, "steps": e.steps,
                          "hold_usd": None if e.credits is None else e.credits / 100, "enough_balance": e.enough,
                          "truncated_samples": e.truncated_samples, "warnings": e.warnings,
                          "params": e.params}, indent=1))
        if changed or warnings or e.truncated_samples or not e.enough:
            sys.exit(f"refusing: settings changed by the server {changed}, warnings {sorted(warnings)}, "
                     f"truncated samples {e.truncated_samples} or too little balance (see above)")
        if not a.yes:
            print("estimate only (free). Add --yes to create this job.")
            return
        name = f"reaction {a.model} {a.method} lr={params['learning_rate']:g} {a.epochs}ep"
        key = hashlib.sha256(json.dumps([train.id, params, name], sort_keys=True).encode()).hexdigest()[:32]
        job_id = client.jobs.create(model=a.model, dataset_id=train.id, layout=LAYOUT, params=params, name=name,
                                    tags=["reaction_prediction"], idempotency_key=key).id
        print(f"job {job_id}; it keeps running if this script stops "
              f"(wait again: python recipes/reaction_prediction/train.py --job {job_id})", flush=True)
    job = client.jobs.wait(job_id, poll_interval=60)
    if job.state != "succeeded":
        sys.exit(f"{job.id}: {job.state} {job.error or ''}")
    client.jobs.wait_checkpoint(job.id)
    bill = client.jobs.billing(job.id)
    print(json.dumps({"job_id": job.id, "tokens_charged": bill.tokens_charged,
                      "charge_usd": bill.charged_credits / 100}, indent=1))


if __name__ == "__main__":
    main()
