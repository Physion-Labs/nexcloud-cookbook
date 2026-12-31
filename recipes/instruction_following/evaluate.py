"""Evaluate a model on the five benchmarks with a NexCloud inference run, then score and compare.

  python recipes/instruction_following/evaluate.py prepare                       # free: download + build test files
  python recipes/instruction_following/evaluate.py run --job job_... --out R/h  # price only (free)
  python recipes/instruction_following/evaluate.py run --job job_... --out R/h --yes    # PAID: answer every item
  python recipes/instruction_following/evaluate.py run --base --out R/base --yes        # the untrained OLMo-3-7B
  python recipes/instruction_following/evaluate.py score R/h R/base               # free
  python recipes/instruction_following/evaluate.py compare R/h R/base             # free: paired differences

`run` starts one inference run for the model, asks every item of the chosen benchmarks (default: all five;
--bench ifeval mmlu ...; --bench dev for the learning-rate dev set) and always stops the run, also on errors and Ctrl-C. Replies are saved as they arrive in
<out>/<benchmark>.jsonl ({"id", "reply", "finish_reason"}); running the same command again resumes. After the run
stops, NexCloud's bill for it (jobs.billing) is printed and saved as <out>/billing_<run id>.json. Every model gets
the same messages (benchmarks.py); NexCloud renders them with the same chat template for every model.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import signal
import time
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import benchmarks as B  # noqa: E402

EVAL = HERE / "data" / "eval"
MODEL = "olmo-3-7b"
CHUNK, SAMPLE_TIMEOUT = 200, 2 * 3600


def test_rows(bench: str) -> list[dict]:
    path = EVAL / f"{bench}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `evaluate.py prepare` first")
    return [json.loads(x) for x in path.read_bytes().decode("utf-8").split("\n") if x]


def prepare(_a) -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    for bench in B.ALL:
        B.download(bench, EVAL / "raw")
        rows = B.build(bench, EVAL / "raw")
        ok = B.write_test_file(bench, rows, EVAL / f"{bench}.jsonl")
        print(f"{bench}: {len(rows):,} items, {'same as' if ok else 'DIFFERS from'} the reference file")
        if not ok:
            raise SystemExit("stopping: check the downloaded files")


# ---------------------------------------------------------------- inference
def saved(path: Path) -> list[dict]:
    """Saved replies; a half-written last line (crash mid-write) is dropped."""
    if not path.exists():
        return []
    lines = path.read_bytes().split(b"\n")
    out = []
    for i, line in enumerate(lines):
        if not line:
            continue
        try:
            out.append(json.loads(line.decode("utf-8")))
        except ValueError:   # also UnicodeDecodeError: a line cut inside a character
            if i != len(lines) - 1:
                raise
            path.write_bytes(b"\n".join(lines[:i]) + (b"\n" if i else b""))
    return out


def sample(live, prompts, max_tokens, attempts=3, **settings):
    """Greedy replies for one chunk; a failed call is retried (10 s, 20 s), the last try in two halves."""
    kw = dict(n=1, max_tokens=max_tokens, temperature=0, timeout=SAMPLE_TIMEOUT)
    kw.update(settings)   # generate.py: sampled replies (n, temperature, top_p, timeout)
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


def save_billing(client, run_id, path: Path) -> None:
    """Print NexCloud's bill for a stopped run and save it to `path` (informational: a failure only prints a note)."""
    try:
        b = client.jobs.billing(run_id)
        rec = b.model_dump(mode="json")
        print(f"bill for {run_id}: {b.billing}, charge ${b.charged_credits / 100:.2f}"
              + (f", tokens {b.usage_charged} at {b.token_prices} cents per million" if b.usage_charged else "")
              + (f", {b.seconds_charged:,} s at ${b.price_per_hour / 100:.2f}/h" if b.seconds_charged else "")
              + ("" if b.billing == "settled" else " (not settled yet: `nextron-cloud jobs billing "
                 f"{run_id}` shows the final charge)"), flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        print(f"saved {path}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"(could not read the bill for {run_id}: {type(e).__name__}: {str(e)[:120]})", flush=True)


def stop_run(client, run_id, name, bill_dir: Path | None = None, bill_prefix: str = "billing") -> None:
    """Stop the run (signals ignored meanwhile); find it by name if start() failed after creating it.
    With bill_dir, the bill of each stopped run is printed and saved as <bill_dir>/<bill_prefix>_<run id>.json."""
    sigs = [s for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s is not None]
    old = {s: signal.signal(s, signal.SIG_IGN) for s in sigs}
    stopped = []
    try:
        ids = [run_id] if run_id else [r.id for r in client.inference.list()
                                       if r.name == name and r.state in ("queued", "starting", "ready")]
        for rid in ids:
            for attempt in range(3):
                try:
                    client.inference.stop(rid)
                    print(f"stopped {rid}", flush=True)
                    stopped.append(rid)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 2:
                        print(f"!!! STOP IT BY HAND: nextron-cloud inference stop {rid}   ({e})", flush=True)
                    time.sleep(5)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    if bill_dir is not None:   # after the signals are restored, so Ctrl-C still works while the bill is read
        for rid in stopped:
            save_billing(client, rid, bill_dir / f"{bill_prefix}_{rid}.json")


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def run(a) -> None:
    out = Path(a.out)
    todo = {}
    for bench in a.bench:
        rows, done = test_rows(bench), saved(out / f"{bench}.jsonl")
        if [d["id"] for d in done] != [r["id"] for r in rows[:len(done)]]:
            raise SystemExit(f"{out / bench}.jsonl holds replies to other items; use another --out")
        print(f"{bench}: {len(rows):,} items, {len(done):,} already answered", flush=True)
        if len(done) < len(rows):
            todo[bench] = rows[len(done):]
    if not todo:
        return
    from nextron_cloud import NexTron
    client = NexTron()
    who = dict(job_id=a.job) if a.job else dict(model=a.model or MODEL)
    quote = client.inference.estimate(max_hours=a.max_hours, **who)
    print(f"inference run of {a.job or a.model or MODEL}: holds ${(quote.credits or 0) / 100:.2f} for at most "
          f"{a.max_hours} h; token prices (cents per million) {quote.token_prices}")
    if quote.credits is None or not quote.enough:
        raise SystemExit("this model cannot be served now, or the balance is too low for the hold shown above")
    if not a.yes:
        print("price only (free). Add --yes to start the run.")
        return
    out.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _interrupt)
    run_id, name = None, f"instruction following eval {out.name} {uuid.uuid4().hex[:8]}"
    try:
        run_id = client.inference.start(max_hours=a.max_hours, idle_timeout=1800, name=name,
                                        tags=["instruction_following"], **who).id
        print(f"started {run_id}; loading the model", flush=True)
        client.inference.wait(run_id, timeout=3600)
        with client.inference.connect(run_id) as live:
            for bench, rows in todo.items():
                with (out / f"{bench}.jsonl").open("a", encoding="utf-8") as f:
                    for start in range(0, len(rows), CHUNK):
                        chunk = rows[start:start + CHUNK]
                        batch = sample(live, [B.messages(bench, r) for r in chunk], B.max_tokens(bench))
                        if len(batch) != len(chunk):
                            raise RuntimeError(f"got {len(batch)} replies for {len(chunk)} prompts")
                        for r, group in zip(chunk, batch):
                            f.write(json.dumps({"id": r["id"], "reply": group[0].text or "",
                                                "finish_reason": group[0].finish_reason}, ensure_ascii=False) + "\n")
                        f.flush()
                        print(f"  {bench}: {start + len(chunk):,}/{len(rows):,} new replies", flush=True)
    except BaseException:
        print("interrupted or failed; replies so far are saved. Run the same command again to resume.", flush=True)
        raise
    finally:
        stop_run(client, run_id, name, bill_dir=out)


# ---------------------------------------------------------------- scoring
def items(folder: Path, bench: str) -> list[dict] | None:
    path = folder / f"{bench}.jsonl"
    if not path.exists() and path.with_suffix(".jsonl.gz").exists():
        import gzip
        path = path.with_suffix(".jsonl.gz")
        data = gzip.decompress(path.read_bytes()).decode("utf-8")
    elif path.exists():
        data = path.read_bytes().decode("utf-8")
    else:
        return None
    replies = {r["id"]: r for r in (json.loads(x) for x in data.split("\n") if x)}
    rows = test_rows(bench)
    missing = [r["id"] for r in rows if r["id"] not in replies]
    if missing:
        raise SystemExit(f"{path}: {len(missing):,} items have no reply (first: {missing[0]})")
    return B.score_items(bench, rows, replies, EVAL / "raw")


def show(bench: str, s: dict) -> str:
    if bench == "ifscale":
        return (f"{s['score']:.2f}% of required words (mean over 50 densities; {s['score_code']:.2f}% by the "
                f"stricter rule in IFScale's code); {s['did_not_stop']}/{s['n']} did not stop")
    text = f"{s['score']:.2f}% ({s['correct']:,}/{s['n']:,})"
    if bench in ("ifeval", B.DEV):
        text += f" prompt-level strict; loose {s['loose']:.2f}%, instruction-level strict {s['instruction_strict']:.2f}%"
        if bench == "ifeval":
            text += (f"; not counted: {', '.join(s['not_counted'])}; {s['cut_off_all']} of all {s['n'] + 2} "
                     f"hit the reply limit")
    if bench == "mmlu":
        text += (f"; committed answer {s['committed']:.2f}% ({s['commits']:,} replies commit to one, "
                 f"{s['committed_when_commits']:.2f}% of them right); {s['no_letter']:,} replies without a "
                 f"leading letter")
    if bench == "guidebench":
        text += f"; invalid format {s['invalid_format']}"
    if "cut_off" in s:
        text += f"; {s['cut_off']:,} hit the reply limit"
    return text


def score(a) -> None:
    for folder in map(Path, a.folders):
        print(folder)
        for bench in a.bench:
            got = items(folder, bench)
            print(f"  {bench:10s} " + ("no replies" if got is None else show(bench, B.summary(bench, got))))


def paired(x: list[float], y: list[float], n_boot: int = 10_000, seed: int = 0) -> dict:
    """Mean difference x - y in points with a paired bootstrap 95% CI; for 0/1 items also the exact McNemar test."""
    n = len(x)
    d = [a - b for a, b in zip(x, y)]
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    out = {"diff_pts": round(sum(d) / n, 2), "ci95_pts": [round(boots[int(0.025 * n_boot)], 2),
                                                          round(boots[int(0.975 * n_boot) - 1], 2)]}
    if all(v in (0, 100) for v in x + y):
        b, c = sum(v > 0 for v in d), sum(v < 0 for v in d)
        k = min(b, c)
        p = min(1.0, 2 * sum(math.comb(b + c, i) for i in range(k + 1)) / 2 ** (b + c)) if b + c else 1.0
        out.update(only_first=b, only_second=c, mcnemar_p=p)
    return out


def compare(a) -> None:
    first, second = Path(a.folders[0]), Path(a.folders[1])
    print(f"{first} minus {second}")
    for bench in a.bench:
        x, y = items(first, bench), items(second, bench)
        if x is None or y is None:
            print(f"  {bench:10s} replies missing")
            continue
        if bench == "ifscale":
            vx, vy = [i["share"] for i in x], [i["share"] for i in y]
        else:
            keep = [i.get("counted", True) for i in x]
            vx = [100.0 * i["correct"] for i, k in zip(x, keep) if k]
            vy = [100.0 * i["correct"] for i, k in zip(y, keep) if k]
        print(f"  {bench:10s} {json.dumps(paired(vx, vy))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="download the benchmarks and build the test files (free)")
    r = sub.add_parser("run", help="answer the benchmarks with a NexCloud inference run")
    who = r.add_mutually_exclusive_group(required=True)
    who.add_argument("--job", help="a training job id (from train.py)")
    who.add_argument("--base", action="store_true", help=f"the untrained {MODEL}")
    who.add_argument("--model", help="another model NexCloud serves, by its name")
    r.add_argument("--out", required=True, help="folder for the replies")
    r.add_argument("--max-hours", type=float, default=3.0)
    r.add_argument("--yes", action="store_true", help="PAID: start the run after the price")
    for name in ("score", "compare"):
        p = sub.add_parser(name)
        p.add_argument("folders", nargs="+" if name == "score" else 2)
    for p in sub.choices.values():
        if p.prog.split()[-1] != "prepare":
            p.add_argument("--bench", nargs="+", choices=B.ALL, default=B.BENCHMARKS,
                           help="default: the five test sets; add dev for the learning-rate dev set")
    a = ap.parse_args()
    {"prepare": prepare, "run": run, "score": score, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
