"""Serve a fine-tuned model on NexCloud, ask every crystal-stability test item, score the replies; always stop the run.

  run      PAID with --yes: start an inference run of --job, send every item of --eval-file not yet in --out
           (25 prompts per call), stop the run (also on Ctrl-C or an error), score. Without --yes it prints the run's
           price. Re-running the same command asks only the missing items.
  score    Free: mean absolute error (MAE), share within 0.05 eV/atom and parse rate, for each replies file
           and for a constant guess (the training median).
  compare  Free: paired difference A - B. MAE: 95% CI resampling whole reduced formulas (items of one formula are not
           independent) and resampling items; within 0.05 eV/atom: items. Percentile bootstrap, 10,000 draws, seed 15.

How an item is sent: the row's user message exactly as stored, no system prompt; greedy (temperature 0), one reply,
max_tokens 32.

Scoring: the prediction is the first number after "ANSWER:" on the last line that has it ("*" and "`" removed, case
ignored, "−" read as "-"). A reply with no number counts as the constant guess 0.17674096 eV/atom (the training
median) in the MAE and as a miss within 0.05 eV/atom. Within 0.05: |prediction - target| <= 0.05 eV/atom.

From the repository root, with R=recipes/crystal_stability:
  python $R/evaluate.py run --job job_... --out $R/results/full_test.jsonl --yes
  python $R/evaluate.py score $R/results/full_test.jsonl
  python $R/evaluate.py compare $R/results/full_test.jsonl $R/results/lora_test.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import re
import signal
import statistics as st
import sys
import time
import uuid
from pathlib import Path

MODEL = "qwen3.8-27b"
MAX_TOKENS, CHUNK, SAMPLE_TIMEOUT = 32, 25, 300
FALLBACK, TOLERANCE = 0.17674096, 0.05
SEED, DRAWS = 15, 10_000
EVAL_FILE = "recipes/crystal_stability/data/test.jsonl"
_ANS = re.compile(r"answer\s*:\s*(.*)", re.IGNORECASE)
_NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


# ------------------------------------------------------------------ parsing and scoring --------------------------
def parse(reply):
    found = None
    for line in (reply or "").splitlines():
        m = _ANS.search(line.replace("*", "").replace("`", ""))
        if m:
            found = m.group(1).strip()
    if not found:
        return None
    m = _NUM.search(found.replace("−", "-").replace(",", ""))
    if not m:
        return None
    v = float(m.group(0))
    return v if math.isfinite(v) else None


def per_item(rows, replies):
    """Absolute error (constant guess if unparsed), and within-0.05 hits (0 or 100), per item."""
    preds = [parse(r) for r in replies]
    golds = [r["target"] for r in rows]
    return {"parsed": [p is not None for p in preds],
            "err": [abs((FALLBACK if p is None else p) - g) for p, g in zip(preds, golds)],
            "within": [100.0 * (p is not None and abs(p - g) <= TOLERANCE) for p, g in zip(preds, golds)]}


def summarise(items):
    return {"n": len(items["err"]),
            "mae": round(st.mean(items["err"]), 5),
            "within_0.05_pct": round(st.mean(items["within"]), 2),
            "parse_rate_pct": round(100 * st.mean(items["parsed"]), 2)}


def load_rows(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def load_replies(path, rows):
    """Replies in file order of the test rows; a missing reply is None (unparsed). Unknown or duplicate ids fail."""
    ids = {r["id"] for r in rows}
    out = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        d = json.loads(line)
        if d["id"] not in ids:
            raise SystemExit(f"{path}: id {d['id']!r} is not in the test file")
        if d["id"] in out:
            raise SystemExit(f"{path}: duplicate id {d['id']!r}")
        out[d["id"]] = d.get("reply")
    missing = len(ids) - len(out)
    if missing:
        print(f"note: {path}: {missing} test rows have no reply (scored as unparsed)", file=sys.stderr)
    return [out.get(r["id"]) for r in rows]


# ------------------------------------------------------------------ paired comparison ------------------------------
def bootstrap(a, b, clusters=None):
    """Mean(a) - mean(b) and its 95% percentile CI; with clusters, whole clusters are resampled (item-weighted)."""
    import numpy as np
    d = np.asarray(a, float) - np.asarray(b, float)
    keys: dict = {}
    idx = np.array([keys.setdefault(c, len(keys)) for c in (clusters or range(len(d)))])
    k = len(keys)
    csum = np.bincount(idx, weights=d, minlength=k)
    ccnt = np.bincount(idx, minlength=k).astype(float)
    rng = np.random.default_rng(SEED)
    means = np.empty(DRAWS)
    step = max(1, 2_000_000 // k)
    for s in range(0, DRAWS, step):
        e = min(DRAWS, s + step)
        draw = rng.integers(0, k, size=(e - s, k))
        means[s:e] = csum[draw].sum(axis=1) / ccnt[draw].sum(axis=1)
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    return {"diff": round(float(d.mean()), 5), "ci95": [round(lo, 5), round(hi, 5)], "resampled_units": k}


def compare(rows, A, B):
    formulas = [r["rformula"] for r in rows]
    return {"mae_formula_ci": bootstrap(A["err"], B["err"], formulas),
            "mae_item_ci": bootstrap(A["err"], B["err"]),
            "mae_relative_pct": round(100 * (st.mean(A["err"]) / st.mean(B["err"]) - 1), 1),
            "within_0.05_points": bootstrap(A["within"], B["within"])}


# ------------------------------------------------------------------ run ------------------------------------------
def saved(path: Path) -> list[dict]:
    """Saved replies; a half-written last line (crash mid-write) is dropped."""
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    out = []
    for i, line in enumerate(lines):
        try:
            out.append(json.loads(line))
        except ValueError:
            if i != len(lines) - 1:
                raise
            path.write_text("".join(lines[:i]), encoding="utf-8")
    return out


def sample(live, chunk, attempts=3):
    """Greedy replies for one chunk; a failed call is retried (10 s, 20 s), the last try in two halves."""
    prompts = [r["messages"] for r in chunk]
    kw = dict(n=1, max_tokens=MAX_TOKENS, temperature=0, timeout=SAMPLE_TIMEOUT)
    for attempt in range(1, attempts + 1):
        try:
            if attempt < attempts or len(prompts) < 2:
                return list(live.sample(prompts, **kw))
            half = len(prompts) // 2
            return [g for part in (prompts[:half], prompts[half:]) for g in live.sample(part, **kw)]
        except TimeoutError:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"  sample failed (attempt {attempt}/{attempts}): {type(e).__name__}: {str(e)[:120]}", flush=True)
            if attempt == attempts:
                raise
            time.sleep(10 * attempt)


def stop_run(client, run_id, name) -> None:
    """Stop the run (signals ignored meanwhile); find it by name if start() failed after creating it."""
    sigs = [s for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s is not None]
    old = {s: signal.signal(s, signal.SIG_IGN) for s in sigs}
    try:
        ids = [run_id] if run_id else [r.id for r in client.inference.list()
                                       if r.name == name and r.state in ("queued", "starting", "ready")]
        for rid in ids:
            for attempt in range(3):
                try:
                    client.inference.stop(rid)
                    print(f"stopped {rid}", flush=True)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 2:
                        print(f"!!! STOP IT BY HAND: nextron-cloud inference stop {rid}   ({e})", flush=True)
                    time.sleep(5)
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def evaluate(client, job_id, eval_file: Path, out: Path, *, yes=False, max_hours=1.0) -> None:
    rows = load_rows(eval_file)
    done = saved(out)
    if [d["id"] for d in done] != [r["id"] for r in rows[:len(done)]]:
        raise SystemExit(f"{out} holds replies to other items; use another --out")
    print(f"{len(rows):,} items, {len(done):,} already answered", flush=True)
    if len(done) >= len(rows):
        return
    quote = client.inference.estimate(job_id=job_id, max_hours=max_hours)
    print(f"inference run of {job_id}: holds ${(quote.credits or 0) / 100:.2f} for at most {max_hours} h; "
          f"token prices (cents per million) {quote.token_prices}")
    if not yes:
        print("price only (free). Add --yes to start the run.")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _interrupt)
    run_id, name = None, f"crystal eval {eval_file.stem} {uuid.uuid4().hex[:8]}"
    try:
        run_id = client.inference.start(job_id=job_id, max_hours=max_hours, idle_timeout=1800, name=name,
                                        tags=["crystal_stability"]).id
        print(f"started {run_id}; loading the model", flush=True)
        client.inference.wait(run_id, timeout=3600)
        with client.inference.connect(run_id) as live, out.open("a", encoding="utf-8") as f:
            for start in range(len(done), len(rows), CHUNK):
                chunk = rows[start:start + CHUNK]
                batch = sample(live, chunk)
                if len(batch) != len(chunk):
                    raise RuntimeError(f"got {len(batch)} replies for {len(chunk)} prompts")
                for r, group in zip(chunk, batch):
                    f.write(json.dumps({"id": r["id"], "reply": group[0].text or "",
                                        "finish_reason": group[0].finish_reason}, ensure_ascii=False) + "\n")
                f.flush()
                done += chunk
                if len(done) % 500 == 0 or len(done) == len(rows):
                    print(f"  {len(done):,}/{len(rows):,} answered", flush=True)
    except BaseException:
        print("interrupted or failed; replies so far are saved. Run the same command again to resume.", flush=True)
        raise
    finally:
        stop_run(client, run_id, name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the crystal-stability items through an inference run; score.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="PAID with --yes: serve a fine-tuned model and ask every item")
    r.add_argument("--job", required=True, help="a fine-tuned job (train.py prints it)")
    r.add_argument("--eval-file", default=EVAL_FILE)
    r.add_argument("--out", required=True, help="replies file (JSONL); re-running resumes it")
    r.add_argument("--max-hours", type=float, default=1.0, help="the run stops itself after this")
    r.add_argument("--yes", action="store_true", help="PAID: start the inference run after the price check")
    s = sub.add_parser("score", help="free")
    s.add_argument("replies", nargs="+")
    s.add_argument("--eval-file", default=EVAL_FILE)
    c = sub.add_parser("compare", help="free: paired A - B")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--eval-file", default=EVAL_FILE)
    a = ap.parse_args()
    rows = load_rows(a.eval_file)
    if a.cmd == "run":
        from nextron_cloud import NexTron
        evaluate(NexTron(), a.job, Path(a.eval_file), Path(a.out), yes=a.yes, max_hours=a.max_hours)
        if a.yes:
            print(json.dumps(summarise(per_item(rows, load_replies(a.out, rows))), indent=1))
    elif a.cmd == "score":
        print(json.dumps({"file": "constant guess (training median)",
                          **summarise(per_item(rows, [f"ANSWER: {FALLBACK}"] * len(rows)))}, indent=1))
        for f in a.replies:
            print(json.dumps({"file": f, **summarise(per_item(rows, load_replies(f, rows)))}, indent=1))
    else:
        A = per_item(rows, load_replies(a.a, rows))
        B = per_item(rows, load_replies(a.b, rows))
        print(json.dumps({"a": a.a, "b": a.b, "mae_a": summarise(A)["mae"], "mae_b": summarise(B)["mae"],
                          "a_minus_b": compare(rows, A, B)}, indent=1))


if __name__ == "__main__":
    main()
