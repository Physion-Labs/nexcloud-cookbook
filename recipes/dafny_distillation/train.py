"""Train the teacher, the distilled student, the gold-only baseline and the matched pair with NexCloud managed SFT.

Recipe (one teacher): a big model is fine-tuned on the gold Dafny solutions, it writes new solutions that the Dafny
checker verifies (generate.py), and a small model is fine-tuned on gold + verified teacher answers.

  teacher   Qwen3.8-27B, full fine-tuning on data/gold_train.jsonl (27,651 rows), LR 1e-5.
  student   Qwen3.5-4B, full fine-tuning on data/student_train.jsonl (42,753 rows = gold + 15,102 verified teacher
            answers), LR 1e-5, validation every 56 steps (667 steps).
  baseline  Qwen3.5-4B, full fine-tuning on gold only, LR 5e-6.
  matched   continues the baseline job (from_job) on 4,096 matched prompts with either gold targets (G) or teacher
            targets (H): LR 5e-6, batch 72, validation every 5 steps (57 steps). data/matched_{gold,teacher}.jsonl
            come from data.py (selection:
            proof-heavy training tasks whose verified teacher answer differs from gold, not verified_cogen, byte size
            within 1.2x of gold; sorted by sha256("dsd-matched-20261217-v1:<task id>"), first 4,096).

All jobs: 1 epoch, cosine schedule, warmup 0.03, weight decay 0.1, gradient clipping 1.0, seed 42,
max_seq_len 65,536, the same validation file data/sft_val.jsonl. These match the five jobs of the
reference run. Default batch 64 (matched: 72), default validation every 36 steps.

Each command: upload the files (datasets check: a ready dataset with the same sha256 is reused, else upload + wait;
jobs.estimate needs an uploaded dataset id, so this happens before the --yes gate: uploading is free and charges
nothing, but it does create a dataset in your NexCloud account) -> jobs.estimate (free: tokens, steps, settings, warnings, truncated samples, hold) -> STOP unless --yes ->
jobs.create (named, tagged dafny_distillation) -> wait until the model can be served by evaluate.py.

  python recipes/dafny_distillation/train.py teacher --print-params      # offline: the settings sent
  python recipes/dafny_distillation/train.py teacher                     # estimate only (free)
  python recipes/dafny_distillation/train.py teacher --yes               # PAID: create, wait
  python recipes/dafny_distillation/train.py student --yes
  python recipes/dafny_distillation/train.py baseline --yes
  python recipes/dafny_distillation/train.py matched --targets gold --from-job job_<baseline> --yes
  python recipes/dafny_distillation/train.py matched --targets teacher --from-job job_<baseline> --yes
  python recipes/dafny_distillation/train.py teacher --job job_...       # wait again for an existing job
  python recipes/dafny_distillation/train.py report                      # free: table of this recipe's jobs
After a job finishes it prints the loss / val_loss summary (jobs.metrics) and the billed charge (jobs.billing), and
saves both to data/jobs/<job id>.json.
Re-running the same command reuses the uploaded datasets and returns the same job (idempotency key).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

DATA = str(Path(__file__).resolve().parent / "data")
TAG = "dafny_distillation"
COMMON = {"train_type": "full", "num_train_epochs": 1, "batch_size": 64, "lr_scheduler_type": "cosine",
          "warmup_ratio": 0.03, "weight_decay": 0.1, "max_grad_norm": 1.0, "seed": 42, "max_seq_len": 65536,
          "eval_steps": 36}
STAGES = {
    "teacher": {"model": "qwen3.8-27b", "train": "gold_train.jsonl", "params": {"learning_rate": 1e-5}},
    "student": {"model": "qwen3.5-4b", "train": "student_train.jsonl",
                "params": {"learning_rate": 1e-5, "eval_steps": 56}},
    "baseline": {"model": "qwen3.5-4b", "train": "gold_train.jsonl", "params": {"learning_rate": 5e-6}},
    "matched": {"model": "qwen3.5-4b", "train": "matched_{targets}.jsonl",
                "params": {"learning_rate": 5e-6, "batch_size": 72, "eval_steps": 5}},
}


def build_params(stage: str, from_job: str | None = None) -> dict:
    p = dict(COMMON, **STAGES[stage]["params"])
    if stage == "matched":
        if not from_job:
            sys.exit("matched needs --from-job (the baseline job id printed by `train.py baseline`)")
        p["from_job"] = from_job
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


def job_summary(client, job_id: str) -> None:
    """Informational: loss / val_loss from jobs.metrics and the bill from jobs.billing, printed and saved to
    data/jobs/<job id>.json. Each read that fails prints a note; nothing else depends on it."""
    out = {"job_id": job_id}
    try:
        pts = client.jobs.metrics(job_id)
        ev = [p for p in pts if p.val_loss is not None]
        out["metrics"] = {"steps": pts[-1].step if pts else None, "total_steps": pts[-1].total_steps if pts else None,
                          "last_loss": pts[-1].loss if pts else None,
                          "first_val_loss": ev[0].val_loss if ev else None, "first_val_step": ev[0].step if ev else None,
                          "last_val_loss": ev[-1].val_loss if ev else None, "last_val_step": ev[-1].step if ev else None}
    except Exception as e:  # noqa: BLE001
        print(f"note: could not read the job's metrics ({type(e).__name__}); see nextron-cloud jobs metrics {job_id}")
    try:
        b = client.jobs.billing(job_id)
        out["billing"] = {"billing": b.billing, "tokens_charged": b.tokens_charged, "price_per_mtok": b.price_per_mtok,
                          "charged_credits": b.charged_credits,
                          "charged_usd": None if b.charged_credits is None else b.charged_credits / 100}
    except Exception as e:  # noqa: BLE001
        print(f"note: could not read the job's bill ({type(e).__name__}); see nextron-cloud jobs billing {job_id}")
    print(json.dumps(out, indent=1))
    try:
        p = Path(DATA) / "jobs" / f"{job_id}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    except OSError as e:
        print(f"note: could not save the job summary ({e})")


def print_report(client) -> None:
    """Free: one row per job tagged dafny_distillation (the SDK's experiments.report, same as
    `nextron-cloud report --tag dafny_distillation --table`)."""
    from nextron_cloud.experiments import report
    cols = ["id", "name", "state", "steps", "loss", "best_val_loss", "best_val_step", "tokens_trained",
            "charged_credits", "training_minutes", "checkpoint_ready"]
    print("\t".join(cols))
    for row in report(client, tag=TAG):
        print("\t".join("" if row.get(c) is None else str(row.get(c)) for c in cols))


def main() -> None:
    ap = argparse.ArgumentParser(description="Dafny distillation: train teacher / student / baseline / matched.")
    ap.add_argument("stage", choices=tuple(STAGES) + ("report",), help="report: free table of this recipe's jobs")
    ap.add_argument("--targets", choices=("gold", "teacher"), help="matched only: which targets to train on")
    ap.add_argument("--from-job", help="matched only: the baseline job to continue")
    ap.add_argument("--train-file", help="default: data/<file of the stage>")
    ap.add_argument("--val-file", default=f"{DATA}/sft_val.jsonl")
    ap.add_argument("--yes", action="store_true", help="PAID: create the job after the estimate")
    ap.add_argument("--job", help="only wait (again) for this existing job")
    ap.add_argument("--print-params", action="store_true", help="offline: print the job settings and exit")
    a = ap.parse_args()
    if a.stage == "report":
        from nextron_cloud import NexTron
        print_report(NexTron())
        return
    if a.stage == "matched" and not a.targets:
        sys.exit("matched needs --targets gold|teacher")
    st = STAGES[a.stage]
    model = st["model"]
    train_file = Path(a.train_file or f"{DATA}/{st['train'].format(targets=a.targets)}")
    params = build_params(a.stage, a.from_job) if not a.job else {}
    label = a.stage + (f" {a.targets}" if a.targets else "")
    if a.print_params:
        print(json.dumps({"stage": label, "model": model, "train_file": str(train_file),
                          "params": params}, indent=1))
        return

    from nextron_cloud import NexTron
    client = NexTron()
    job_id = a.job
    if not job_id:
        print("uploading / reusing the training and validation files: free, nothing is charged "
              "(jobs.estimate needs an uploaded dataset)", flush=True)
        train, val = upload(client, train_file), upload(client, Path(a.val_file))
        params["val_dataset_id"] = val.id
        e = client.jobs.estimate(model=model, dataset_id=train.id, params=params)
        echo = e.params or {}
        changed = {k: (v, echo.get(k)) for k, v in params.items() if echo.get(k) != v}
        print(json.dumps({"stage": label, "model": model, "dataset": train.id, "val_dataset": val.id,
                          "tokens": e.tokens, "steps": e.steps,
                          "hold_usd": None if e.credits is None else e.credits / 100, "enough_balance": e.enough,
                          "truncated_samples": e.truncated_samples, "warnings": e.warnings, "params": e.params},
                         indent=1))
        if changed or e.warnings or e.truncated_samples or not e.enough:
            sys.exit(f"refusing: settings changed by the server {changed}, warnings, truncated samples "
                     f"{e.truncated_samples} or too little balance (see above)")
        if not a.yes:
            print("estimate only (free). Add --yes to create this job.")
            return
        name = f"dafny distill {label} {model} lr={params['learning_rate']:g}"
        key = hashlib.sha256(json.dumps([model, train.id, params, name], sort_keys=True).encode()).hexdigest()[:32]
        job_id = client.jobs.create(model=model, dataset_id=train.id, params=params, name=name,
                                    tags=[TAG, f"{TAG}:{a.stage}"], idempotency_key=key).id
        print(f"job {job_id}; it keeps running if this script stops "
              f"(wait again: python recipes/dafny_distillation/train.py {a.stage} --job {job_id})", flush=True)
    job = client.jobs.wait(job_id, poll_interval=60)
    if job.state != "succeeded":
        sys.exit(f"{job.id}: {job.state} {job.error or ''}")
    client.jobs.wait_checkpoint(job.id)
    bill = client.jobs.billing(job.id)
    print(json.dumps({"job_id": job.id, "tokens_charged": bill.tokens_charged}, indent=1))
    job_summary(client, job.id)


if __name__ == "__main__":
    main()
