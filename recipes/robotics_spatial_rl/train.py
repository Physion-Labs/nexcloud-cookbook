"""Reinforcement learning for spatial reasoning: one NexCloud RL run on Qwen4-35B-A3B, 60 steps from the base model.

    python recipes/robotics_spatial_rl/train.py                 # price (free): what the run holds, token prices
    python recipes/robotics_spatial_rl/train.py --yes           # PAID: about $12 at list price, about 1.5 h
    python recipes/robotics_spatial_rl/train.py --filter --yes  # PAID, optional: recompute the filter (see below)

What one run does (all on NexCloud; this script only sends prompts, scores replies and asks for training steps):

  1. Filter (done once; the result ships in data_shipped/filter_counts.jsonl.gz). The base model answered each of
     the 20,000 pool questions 8 times (temperature 1.0, at most 256 tokens). Questions it got right 8 of 8 times, or
     0 of 8 times with no reply cut short, are set aside: every answer would get the same reward, so they teach
     nothing. 13,749 questions remain. `--filter` recomputes this with the base model instead of using the shipped counts.
  2. 60 steps. Each step draws 48 questions: a question type uniformly at random among the 14 types, then a question
     of that type (so rare types get as much practice as common ones). Every 2-option SAT question is also asked with
     its two options swapped, so the model cannot win by preferring one letter: 62 to 81 prompts per step.
  3. The model answers each prompt 16 times (temperature 1.0, at most 1,024 tokens). Reward: 1 for the right answer,
     0 for a wrong one; a reply cut at 1,024 tokens gets -1, and a reply longer than 768 tokens loses up to 1 point
     in proportion (a soft length penalty).
  4. Only prompts whose 16 replies got different rewards carry a learning signal. The first 40 of them (in draw order)
     are trained: one PPO step with group-normalized advantages (reward minus the group's mean, divided by its
     standard deviation), clip window 0.8 to 1.28, learning rate 2e-6, split over 8 optimizer steps.
  5. A question whose 16 replies were all right or all wrong (none cut) is removed for the rest of the run. As the
     model improves, fewer prompts disagree: 40 trained at the start, 6 to 20 per step (11 on average) from step 40.
  6. Every 20 steps the model answers the 2,552 dev questions greedily, for the log only (nothing is chosen on it).
     At the end NexCloud saves the step-60 weights; the run id is the model id for evaluate.py.

Over 60 steps this samples 4,093 prompts and trains on 1,232 of them (a question and its 16 answers each).
Logs: <out>/steps.jsonl (one line per step), <out>/dev.jsonl, and NexCloud's own <out>/nxc/{metrics,rollouts}.jsonl.
The images are uploaded once as a NexCloud dataset before the run starts (checked by the server, not billed as run
time). The run always stops when the script ends, also on errors and Ctrl-C. There is no resume: a second --yes is a
new paid run, so it needs a new --out. Needs data.py and evaluate.py prepare first.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import signal
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import benchmarks as B  # noqa: E402  same answer parser as the evaluation

DATA = HERE / "data"
SHIPPED = HERE / "data_shipped"
MODEL = "qwen4-35b-a3b"
STEPS, DRAWS, REPLIES, TRAIN_GROUPS = 60, 48, 16, 40
MAX_TOKENS, OVERLONG = 1024, 256
LR, LOSS, ADVANTAGE, CLIP_LOW, CLIP_HIGH, SUBSTEPS = 2e-6, "ppo", "normalized", 0.8, 1.28, 8
DEV_EVERY, SEED = 20, 0


def load(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        return [json.loads(x) for x in f.read().split(b"\n") if x.strip()]


def prompt(row: dict) -> list[dict]:
    """The row's messages, with image paths made absolute (data.py writes them relative to data/)."""
    msgs = json.loads(json.dumps(row["messages"]))
    for part in msgs[1]["content"]:
        if part["type"] == "image":
            part["image"] = str(DATA / part["image"])
    return msgs


def swapped(row: dict) -> dict | None:
    """A 2-option SAT question with options A and B swapped (and the answer flipped)."""
    meta = row["_meta"]
    if meta["bench"] != "sat" or len(meta["allowed"]) != 2:
        return None
    text = row["messages"][1]["content"][-1]["text"]
    m = re.match(r"(?s)(.*)\nA\. (.*)\nB\. (.*)(\nAnswer with the letter.*)$", text)
    if not m:
        return None
    r = json.loads(json.dumps(row))
    r["messages"][1]["content"][-1]["text"] = f"{m.group(1)}\nA. {m.group(3)}\nB. {m.group(2)}{m.group(4)}"
    r["_meta"] = {**meta, "id": meta["id"] + ":swap", "answer": "B" if meta["answer"] == "A" else "A"}
    return r


def reward(sample, meta: dict) -> float:
    """1 if right, else 0; -1 if cut at MAX_TOKENS; minus up to 1 for replies longer than MAX_TOKENS - OVERLONG."""
    if sample.finish_reason != "stop":
        return -1.0
    right = float(B.correct(sample.text, sample.finish_reason, meta))
    return right + min(0.0, ((MAX_TOKENS - OVERLONG) - sample.tokens) / OVERLONG)


class Sampler:
    """Equal share per question type, then uniform within the type; questions can be removed during the run."""

    def __init__(self, pool: list[dict], drop: set[str], rng: random.Random):
        self.rng = rng
        self.live: dict[str, list[dict]] = defaultdict(list)
        for r in pool:
            if r["_meta"]["id"] not in drop:
                self.live[r["_meta"]["type"]].append(r)

    def draw(self, k: int) -> list[dict]:
        types = sorted(t for t, v in self.live.items() if v)
        if not types:
            raise SystemExit("every question was removed")
        picks = [self.rng.choice(types) for _ in range(k)]
        return [self.rng.choice(self.live[t]) for t in picks]

    def remove(self, row: dict) -> None:
        t = row["_meta"]["type"]
        self.live[t] = [r for r in self.live[t] if r["_meta"]["id"] != row["_meta"]["id"]]

    def sizes(self) -> dict[str, int]:
        return {t: len(v) for t, v in sorted(self.live.items())}


def dev_eval(live, dev: list[dict], step: int, log) -> dict:
    """Greedy dev accuracy (log only): XVR per row; SAT counts a question only if both answer orders are right."""
    try:
        batch = []
        for start in range(0, len(dev), 512):
            batch += live.sample([prompt(r) for r in dev[start:start + 512]], n=1, max_tokens=MAX_TOKENS,
                                 temperature=0.0, timeout=1800)
    except Exception as e:  # noqa: BLE001  the dev check is for the log only: training goes on without it
        print(f"dev check at step {step} failed ({type(e).__name__}: {e}); training continues", flush=True)
        return {}
    xvr, sat = [], defaultdict(list)
    for r, group in zip(dev, batch):
        m = r["_meta"]
        ok = B.answer_of(group[0].text, m) == m["answer"]
        if m["bench"] == "sat":
            sat[m["id"].replace(":swap", "")].append(ok)
        else:
            xvr.append(ok)
    s = [all(v) for v in sat.values()]
    out = {"step": step, "xvr": round(100 * sum(xvr) / max(1, len(xvr)), 2),
           "sat_both_orders": round(100 * sum(s) / max(1, len(s)), 2)}
    out["mean"] = round((out["xvr"] + out["sat_both_orders"]) / 2, 2)
    log.write(json.dumps(out) + "\n")
    log.flush()
    print("dev", json.dumps(out), flush=True)
    return out


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def stop_run(client, run_id: str | None, name: str, started_after: float) -> None:
    """Stop the run (also one whose start call failed after creating it); never leaves it running silently."""
    for sig in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, signal.SIG_IGN)
    try:
        if run_id is None:   # start may have created the run and then failed: find the run made since by its name
            found = [r for r in client.rl.list() if r.name == name and r.created >= started_after
                     and r.state in ("queued", "starting", "ready")]
            run_id = found[0].id if found else None
        if run_id is None:
            return
        run = client.rl.get(run_id)
        if run.close_requested or run.state in ("closing", "closed", "failed"):
            return   # already stopping or stopped (for example after live.finish())
    except Exception as e:  # noqa: BLE001
        print(f"could not check the run ({type(e).__name__}: {e}); check `nextron-cloud rl list` and stop any "
              f"run of yours still running", flush=True)
        if run_id is None:
            return
    for attempt in range(3):
        try:
            client.rl.stop(run_id)
            print(f"stopped {run_id}", flush=True)
            return
        except Exception as e:  # noqa: BLE001
            print(f"stop failed ({type(e).__name__}: {e}); retrying", flush=True)
            time.sleep(10 * (attempt + 1))
    print(f"COULD NOT STOP {run_id}: run `nextron-cloud rl stop {run_id}` now", flush=True)


def show_rl_metrics(client, run_id: str, out: Path) -> None:
    """Print NexCloud's own reward per step (client.rl.metrics) and save it as <out>/rl_metrics.json (informational)."""
    try:
        m = [x.model_dump() for x in client.rl.metrics(run_id)]
        (out / "rl_metrics.json").write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
        cells = [f"{x['step']}:{x['reward_mean']:.3f}" for x in m if x.get("reward_mean") is not None]
        print(f"NexCloud's record, mean reward per step ({len(m)} steps):", flush=True)
        for i in range(0, len(cells), 10):
            print("  " + "  ".join(cells[i:i + 10]), flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"could not read the run's metrics ({type(e).__name__}: {e}); see `nextron-cloud rl metrics {run_id}`",
              flush=True)


def filter_counts(live, pool: list[dict], out: Path) -> list[dict]:
    """The base model answers every pool question 8 times; writes {id, right, n, cut} per question."""
    rows = []
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for start in range(0, len(pool), 256):
            chunk = pool[start:start + 256]
            batch = live.sample([prompt(r) for r in chunk], n=8, max_tokens=256, temperature=1.0, timeout=1800)
            for r, group in zip(chunk, batch):
                d = {"id": r["_meta"]["id"], "right": sum(B.correct(s.text, s.finish_reason, r["_meta"]) for s in group),
                     "n": len(group), "cut": sum(s.finish_reason != "stop" for s in group)}
                rows.append(d)
                f.write(json.dumps(d) + "\n")
            print(f"  filter {start + len(chunk):,}/{len(pool):,}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "run", help="logs (default results/run)")
    ap.add_argument("--max-hours", type=float, default=5.0, help="the run stops itself after this (default 5)")
    ap.add_argument("--filter", action="store_true",
                    help="recompute the filter with the base model first (paid: 160,000 more replies; give it time "
                         "with --max-hours 8)")
    ap.add_argument("--images-dataset", help="the images dataset id printed by an earlier --yes (skips the upload)")
    ap.add_argument("--yes", action="store_true", help="PAID: start the RL run")
    a = ap.parse_args()

    pool, dev = load(DATA / "pool.jsonl"), load(DATA / "dev.jsonl")
    B.load_xvr_parser()  # exits unless evaluate.py prepare fetched the official XVR answer parser
    images = sorted({p["image"] for r in pool + dev for p in r["messages"][1]["content"] if p["type"] == "image"})
    missing = [i for i in images if not (DATA / i).exists()]
    if missing:
        raise SystemExit(f"{len(missing):,} images missing under {DATA} (e.g. {missing[0]}): run data.py first")
    print(f"{len(pool):,} pool questions, {len(dev):,} dev questions, {len(images):,} images", flush=True)

    from nextron_cloud import NexTron
    client = NexTron()
    quote = client.rl.estimate(model=MODEL, max_hours=a.max_hours)
    if quote.credits is None or not quote.enough:
        raise SystemExit("this model has no RL runs now, or the balance is too low for the hold")
    print(f"RL run of {MODEL}: holds ${quote.credits / 100:.2f} for at most {a.max_hours} h (the run pays for its "
          f"tokens, the rest is returned); token prices, cents per million: {quote.token_prices}")
    if not a.yes:
        print("price only (free). Add --yes to start the run.")
        return

    if (a.out / "steps.jsonl").exists():
        raise SystemExit(f"{a.out} already holds a run's logs; there is no resume: choose another --out")
    a.out.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _interrupt)
    run_id, name, started_after = None, f"spatial reasoning RL {time.strftime('%Y%m%d-%H%M%S')}", time.time()
    try:
        dataset = a.images_dataset
        if dataset is None:   # uploaded and checked before the run starts, so the run is not billed while it uploads
            print(f"uploading {len(images):,} images (1.81 GB) as a NexCloud dataset", flush=True)
            dataset = client.datasets.upload_images([str(DATA / i) for i in images], name="spatial reasoning images",
                                                    timeout=3 * 3600).id
            print(f"images dataset {dataset} (reuse it with --images-dataset {dataset})", flush=True)
        elif client.datasets.get(dataset).state != "ready":
            raise SystemExit(f"images dataset {dataset} is not ready; leave out --images-dataset to upload again")
        started_after = time.time() - 60
        run_id = client.rl.start(model=MODEL, max_hours=a.max_hours, images=True, idle_timeout=3600, name=name,
                                 tags=["robotics_spatial_rl"]).id
        print(f"started {run_id}; waiting for it to be ready", flush=True)
        client.rl.wait(run_id, timeout=3 * 3600)
        with client.rl.connect(run_id, log_dir=a.out / "nxc") as live:
            live.add_images([str(DATA / i) for i in images], dataset_id=dataset)   # the run takes the checked dataset
            counts = filter_counts(live, pool, a.out / "filter_counts.jsonl") if a.filter \
                else load(SHIPPED / "filter_counts.jsonl.gz")
            drop = {d["id"] for d in counts if d["right"] == d["n"] or (d["right"] == 0 and d["cut"] == 0)}
            sampler = Sampler(pool, drop, random.Random(SEED))
            print(f"set aside {len(drop):,}; training pool by type: {sampler.sizes()}", flush=True)
            with (a.out / "steps.jsonl").open("a", encoding="utf-8") as steps, \
                    (a.out / "dev.jsonl").open("a", encoding="utf-8") as devlog:
                for step in range(1, STEPS + 1):
                    rows = sampler.draw(DRAWS)
                    rows += [s for r in rows if (s := swapped(r)) is not None]
                    batch = live.sample([prompt(r) for r in rows], n=REPLIES, max_tokens=MAX_TOKENS,
                                        temperature=1.0, timeout=1800)
                    rewards = [[reward(s, r["_meta"]) for s in group] for r, group in zip(rows, batch)]
                    # swapped copies come after the draws, so when 40 or more originals have mixed rewards the cap
                    # drops the copies first; the reference run did the same
                    keep = [j for j, g in enumerate(rewards) if max(g) > min(g)][:TRAIN_GROUPS]
                    res = None
                    if keep:
                        res = live.train([batch[j] for j in keep], [rewards[j] for j in keep], learning_rate=LR,
                                         loss=LOSS, advantage=ADVANTAGE, clip_low=CLIP_LOW, clip_high=CLIP_HIGH,
                                         substeps=SUBSTEPS)
                    for r, group in zip(rows, batch):
                        right = sum(B.correct(s.text, s.finish_reason, r["_meta"]) for s in group)
                        cut = any(s.finish_reason != "stop" for s in group)
                        if right in (0, len(group)) and not cut and not r["_meta"]["id"].endswith(":swap"):
                            sampler.remove(r)
                    flat = [x for g in rewards for x in g]
                    rec = {"step": step, "prompts": len(rows), "trained": len(keep),
                           "reward_mean": round(sum(flat) / len(flat), 4), "nexcloud": res.model_dump() if res else None}
                    steps.write(json.dumps(rec) + "\n")
                    steps.flush()
                    print(f"step {step}/{STEPS}: {len(rows)} prompts, {len(keep)} trained, "
                          f"mean reward {rec['reward_mean']:.3f}", flush=True)
                    if step % DEV_EVERY == 0:
                        dev_eval(live, dev, step, devlog)
            live.finish()   # NexCloud saves the step-60 weights and stops the run
        print(f"done: model {run_id}. NexCloud saves it in a few minutes; then serve it with "
              f"evaluate.py run --job {run_id}", flush=True)
        show_rl_metrics(client, run_id, a.out)
    finally:
        stop_run(client, run_id, name, started_after)


if __name__ == "__main__":
    main()
