"""Fully fine-tune Qwen4-35B-A3B on chess puzzles with NexCloud managed SFT.

Steps: upload the training and validation files -> jobs.estimate (free: tokens, steps, settings, warnings, cost) ->
STOP unless --yes -> jobs.create -> wait until the trained model can be served by evaluate.py -> print the charge
(jobs.billing) and the loss curve (jobs.metrics: steps, last training loss, first and last validation loss; also saved
to data/<job id>_loss.json).

Defaults are the settings behind README.md: full fine-tuning, 1 epoch over the 3,815,766 curated puzzles, batch 512,
LR 4e-5, cosine schedule, warmup 0.03, weight decay 0.1, gradient clipping at 1.0, seed 42, validation loss every
370 steps on sft_val_2k.jsonl. max_seq_len is NexCloud's default (the longest sample is under 300 tokens).

  python recipes/chess_puzzles/train.py --print-params      # offline: the settings sent to NexCloud
  python recipes/chess_puzzles/train.py                     # estimate only
  python recipes/chess_puzzles/train.py --yes               # PAID ($249.06 at list price): create, wait, print job id
  python recipes/chess_puzzles/train.py --train-file recipes/chess_puzzles/data/sft_train_1m.jsonl --eval-steps 100
  python recipes/chess_puzzles/train.py --job job_...       # wait again for a job created earlier
The first run uploads the training file (1.7 GB) and the validation file; uploads are free. Re-running the same
command reuses the uploaded datasets and returns the same job. The charge is at the list price when this was written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MODEL = "qwen4-35b-a3b"
COMMON = {"train_type": "full", "batch_size": 512, "lr_scheduler_type": "cosine", "warmup_ratio": 0.03,
          "weight_decay": 0.1, "max_grad_norm": 1.0, "seed": 42, "eval_steps": 370}
DEFAULT_LR = 4e-5
DATA = "recipes/chess_puzzles/data"


def build_params(lr: float | None = None, epochs: int = 1, eval_steps: int | None = None) -> dict:
    p = dict(COMMON, learning_rate=DEFAULT_LR if lr is None else lr, num_train_epochs=epochs)
    if eval_steps:
        p["eval_steps"] = eval_steps
    return p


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
    ap = argparse.ArgumentParser(description="Fully fine-tune Qwen4-35B-A3B on chess puzzles with NexCloud.")
    ap.add_argument("--train-file", default=f"{DATA}/sft_train_curated.jsonl")
    ap.add_argument("--val-file", default=f"{DATA}/sft_val_2k.jsonl")
    ap.add_argument("--lr", type=float, help=f"default {DEFAULT_LR:g}")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--eval-steps", type=int, help="steps between validation passes (default 370)")
    ap.add_argument("--yes", action="store_true", help="PAID: create the job after the estimate")
    ap.add_argument("--job", help="only wait (again) for this existing job")
    ap.add_argument("--print-params", action="store_true", help="offline: print the job settings and exit")
    a = ap.parse_args()
    params = build_params(a.lr, a.epochs, a.eval_steps)
    if a.print_params:
        print(json.dumps({"model": MODEL, "params": params}, indent=1))
        return

    from nextron_cloud import NexTron
    client = NexTron()
    job_id = a.job
    if not job_id:
        train, val = upload(client, Path(a.train_file)), upload(client, Path(a.val_file))
        params["val_dataset_id"] = val.id
        e = client.jobs.estimate(model=MODEL, dataset_id=train.id, params=params)
        echo = e.params or {}
        changed = {k: (v, echo.get(k)) for k, v in params.items() if echo.get(k) != v}
        print(json.dumps({"dataset": train.id, "val_dataset": val.id, "tokens": e.tokens, "steps": e.steps,
                          "hold_usd": None if e.credits is None else e.credits / 100, "enough_balance": e.enough,
                          "truncated_samples": e.truncated_samples, "warnings": e.warnings, "params": e.params},
                         indent=1))
        if changed or e.warnings or e.truncated_samples or not e.enough:
            sys.exit(f"refusing: settings changed by the server {changed}, warnings, truncated samples "
                     f"{e.truncated_samples} or too little balance (see above)")
        if not a.yes:
            print("estimate only (free). Add --yes to create this job.")
            return
        name = f"chess full lr={params['learning_rate']:g} {a.epochs}ep {Path(a.train_file).stem}"
        key = hashlib.sha256(json.dumps([train.id, params, name], sort_keys=True).encode()).hexdigest()[:32]
        job_id = client.jobs.create(model=MODEL, dataset_id=train.id, params=params, name=name,
                                    tags=["chess_puzzles"], idempotency_key=key).id
        print(f"job {job_id}; it keeps running if this script stops "
              f"(wait again: python recipes/chess_puzzles/train.py --job {job_id})", flush=True)
    job = client.jobs.wait(job_id, poll_interval=60)
    if job.state != "succeeded":
        sys.exit(f"{job.id}: {job.state} {job.error or ''}")
    client.jobs.wait_checkpoint(job.id)
    bill = client.jobs.billing(job.id)
    print(json.dumps({"job_id": job.id, "tokens_charged": bill.tokens_charged,
                      "charge_usd": bill.charged_credits / 100}, indent=1))
    loss_summary(client, job.id)


def loss_summary(client, job_id: str) -> None:
    """Free: print the job's training and validation loss (jobs.metrics) and save it to data/<job id>_loss.json.
    Informational only: a failure prints a note and nothing else changes."""
    try:
        points = client.jobs.metrics(job_id)
        val = [p for p in points if p.val_loss is not None]
        summary = {"job_id": job_id, "steps": points[-1].step if points else 0,
                   "total_steps": points[-1].total_steps if points else None,
                   "last_train_loss": points[-1].loss if points else None,
                   "first_val_loss": val[0].val_loss if val else None,
                   "last_val_loss": val[-1].val_loss if val else None,
                   "val_loss": [[p.step, p.val_loss] for p in val]}
        print(json.dumps({k: v for k, v in summary.items() if k != "val_loss"}, indent=1))
        out = Path(DATA) / f"{job_id}_loss.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(f"loss curve saved to {out}")
    except Exception as e:  # noqa: BLE001
        print(f"note: could not read the loss curve ({type(e).__name__}: {str(e)[:120]}); "
              f"see it with: nextron-cloud jobs metrics {job_id}")


if __name__ == "__main__":
    main()
