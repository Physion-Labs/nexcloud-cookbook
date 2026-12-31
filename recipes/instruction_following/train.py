"""Fully fine-tune OLMo-3-7B for instruction following in three NexCloud SFT stages, each starting from the last.

    stage 1  base model        -> broad chat         93 steps on stage1_train.jsonl (28,478 conversations seen)
    stage 2  stage-1 model     -> verified constraints   2 epochs on stage2_train.jsonl (7,784 conversations)
    stage 3  stage-2 model     -> new verified examples  2 epochs on stage3_train.jsonl (13,580 conversations)

Each run: upload the files (free) -> jobs.estimate (free: tokens, steps, settings, warnings, cost) -> STOP unless
--yes -> jobs.create -> wait until the model is ready -> print the job id that the next stage (and evaluate.py) takes.

  python recipes/instruction_following/train.py --stage 1 --print-params      # offline: the settings sent
  python recipes/instruction_following/train.py --stage 1                     # estimate only
  python recipes/instruction_following/train.py --stage 1 --yes               # PAID ($48.76 at list price)
  python recipes/instruction_following/train.py --stage 2 --from-job job_... --yes   # PAID ($15.22)
  python recipes/instruction_following/train.py --stage 3 --from-job job_... --yes   # PAID ($3.85)
  python recipes/instruction_following/train.py --job job_...                 # wait again for a job created earlier
  python recipes/instruction_following/train.py report                        # free: table of this recipe's jobs
  python recipes/instruction_following/train.py --stage single-only --from-job <stage-1 job>   # ablation ($8.30)
  python recipes/instruction_following/train.py --stage small-stage3 --from-job <stage-2 job>  # ablation ($0.86)

Settings shared by every stage: full fine-tuning, linear schedule with 3% warmup, weight decay 0, AdamW betas
0.9/0.95, gradient clipping 1.0, max_seq_len 65,536, seed 42. Stages 1 and 2 leave the batch to NexCloud's default (it
packs by tokens: 257 to 348 conversations per step in stage 1 (28,478 in all) and about 520 in stage 2); stage 3 sets batch_size 232.
Stages 1 and 2 report validation loss on stage1_val.jsonl. Charges are at the list price when this was written
($0.50 per million training tokens). Re-running the same command reuses the uploaded datasets and returns the same job (a new one if that job failed).
When a job finishes, its losses (jobs.metrics) are printed and saved as data/jobs/<job id>.metrics.json.
`report` prints NexCloud's report (experiments.report) for every job tagged instruction_following, like
`nextron-cloud report --tag instruction_following --table`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MODEL = "olmo-3-7b"
DATA = Path(__file__).resolve().parent / "data"
COMMON = {"train_type": "full", "lr_scheduler_type": "linear", "warmup_ratio": 0.03, "weight_decay": 0.0,
          "max_grad_norm": 1.0, "adam_beta1": 0.9, "adam_beta2": 0.95, "max_seq_len": 65536, "seed": 42}
STAGES = {
    1: {"train": "stage1_train.jsonl", "val": "stage1_val.jsonl",
        "params": {"learning_rate": 8e-5, "max_steps": 93, "eval_steps": 9}},
    2: {"train": "stage2_train.jsonl", "val": "stage1_val.jsonl",
        "params": {"learning_rate": 4e-5, "num_train_epochs": 2, "eval_steps": 8}},
    3: {"train": "stage3_train.jsonl", "val": None,
        "params": {"learning_rate": 2e-5, "num_train_epochs": 2, "batch_size": 232}},
    # The two ablations in the README (data.py --stage ablations writes their files).
    "single-only": {"train": "ablation_single_only_train.jsonl", "val": "stage1_val.jsonl", "parent": 1,
                    "params": {"learning_rate": 4e-5, "num_train_epochs": 2, "eval_steps": 4},
                    "accept_warnings": ["FEW_STEPS"]},   # 16 steps, as in the reported ablation
    "small-stage3": {"train": "ablation_small_stage3_train.jsonl", "val": None, "parent": 2,
                     "params": {"learning_rate": 2e-5, "num_train_epochs": 2, "batch_size": 208}},
}
PARENT = {1: None, 2: 1, 3: 2, "single-only": 1, "small-stage3": 2}


def build_params(stage, lr: float | None = None, from_job: str | None = None) -> dict:
    p = dict(COMMON, **STAGES[stage]["params"])
    if lr is not None:
        p["learning_rate"] = lr
    if from_job:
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


TAG = "instruction_following"
REPORT_COLUMNS = ["id", "name", "state", "steps", "loss", "best_val_loss", "best_val_step", "tokens_trained",
                  "charged_credits", "training_minutes", "checkpoint_ready"]


def report(client) -> None:
    """Free: one row per job of this recipe (NexCloud's experiments.report, the same rows as `nextron-cloud report`)."""
    from nextron_cloud import experiments
    rows = experiments.report(client, tag=TAG)
    print("\t".join(REPORT_COLUMNS))
    for row in rows:
        print("\t".join("" if row.get(c) is None else str(row.get(c)) for c in REPORT_COLUMNS))


def save_losses(client, job_id: str) -> None:
    """Print the job's losses (jobs.metrics) and save them to data/jobs/<job id>.metrics.json.
    Informational: a failure only prints a note."""
    try:
        points = client.jobs.metrics(job_id)
        evals = [p for p in points if p.val_loss is not None]
        rec = {"job_id": job_id, "steps": points[-1].step if points else None,
               "total_steps": points[-1].total_steps if points else None,
               "last_loss": points[-1].loss if points else None,
               "first_val_loss": evals[0].val_loss if evals else None,
               "first_val_step": evals[0].step if evals else None,
               "last_val_loss": evals[-1].val_loss if evals else None,
               "last_val_step": evals[-1].step if evals else None}
        print(json.dumps(rec, indent=1), flush=True)
        path = DATA / "jobs" / f"{job_id}.metrics.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        print(f"saved {path}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"(could not read the losses of {job_id}: {type(e).__name__}: {str(e)[:120]})", flush=True)


def main() -> None:
    if sys.argv[1:2] == ["report"]:
        from nextron_cloud import NexTron
        report(NexTron())
        return
    ap = argparse.ArgumentParser(description="Three-stage full fine-tuning of OLMo-3-7B for instruction following.")
    ap.add_argument("--stage", choices=["1", "2", "3", "single-only", "small-stage3"],
                    help="1, 2, 3, or one of the two ablations (single-only starts from stage 1, small-stage3 from 2)")
    ap.add_argument("--from-job", help="the job id printed by the stage this one starts from")
    ap.add_argument("--train-file", help="default: the stage's file in data/ (see STAGES)")
    ap.add_argument("--lr", type=float, help="override the stage's learning rate")
    ap.add_argument("--yes", action="store_true", help="PAID: create the job after the estimate")
    ap.add_argument("--job", help="only wait (again) for this existing job; other options are ignored")
    ap.add_argument("--print-params", action="store_true", help="offline: print the job settings and exit")
    a = ap.parse_args()
    if not a.job and not a.stage:
        ap.error("give --stage (or --job to wait for an existing job)")
    if a.stage and a.stage.isdigit():
        a.stage = int(a.stage)
    if a.stage and PARENT[a.stage] and not a.from_job and not a.print_params:
        ap.error(f"{a.stage} starts from the stage-{PARENT[a.stage]} model: give --from-job")
    if a.stage == 1 and a.from_job:
        ap.error("stage 1 starts from the base model; --from-job is for the later stages")
    params = build_params(a.stage, a.lr, a.from_job) if a.stage else {}
    if a.print_params:
        print(json.dumps({"model": MODEL, "params": params}, indent=1))
        return

    from nextron_cloud import NexTron
    client = NexTron()
    job_id = a.job
    if not job_id:
        cfg = STAGES[a.stage]
        train = upload(client, Path(a.train_file or f"{DATA}/{cfg['train']}"))
        if cfg["val"]:
            params["val_dataset_id"] = upload(client, Path(f"{DATA}/{cfg['val']}")).id
        e = client.jobs.estimate(model=MODEL, dataset_id=train.id, params=params)
        echo = e.params or {}
        changed = {k: (v, echo.get(k)) for k, v in params.items() if echo.get(k) != v}
        print(json.dumps({"stage": a.stage, "dataset": train.id, "tokens": e.tokens, "steps": e.steps,
                          "hold_usd": None if e.credits is None else e.credits / 100, "enough_balance": e.enough,
                          "truncated_samples": e.truncated_samples, "warnings": e.warnings, "params": e.params},
                         indent=1))
        unexpected = [w for w in e.warnings or [] if w.get("code") not in cfg.get("accept_warnings", [])]
        if changed or unexpected or e.truncated_samples or not e.enough:
            sys.exit(f"refusing: settings changed by the server {changed}, warnings, truncated samples "
                     f"{e.truncated_samples} or too little balance (see above)")
        if not a.yes:
            print("estimate only (free). Add --yes to create this job.")
            return
        name = f"instruction following stage {a.stage} lr={params['learning_rate']:g}"
        key = hashlib.sha256(json.dumps([train.id, params, name], sort_keys=True).encode()).hexdigest()[:32]
        job_id = client.jobs.create(model=MODEL, dataset_id=train.id, params=params, name=name,
                                    tags=[TAG], idempotency_key=key).id
        print(f"job {job_id}; it keeps running if this script stops "
              f"(wait again: python recipes/instruction_following/train.py --job {job_id})", flush=True)
    job = client.jobs.wait(job_id, poll_interval=60)
    if job.state != "succeeded":
        sys.exit(f"{job.id}: {job.state} {job.error or ''}")
    client.jobs.wait_checkpoint(job.id)
    save_losses(client, job.id)
    bill = client.jobs.billing(job.id)
    print(json.dumps({"job_id": job.id, "tokens_charged": bill.tokens_charged,
                      "charge_usd": bill.charged_credits / 100,
                      "next": "pass this job id as --from-job to the next stage, or as --job to evaluate.py"}, indent=1))


if __name__ == "__main__":
    main()
