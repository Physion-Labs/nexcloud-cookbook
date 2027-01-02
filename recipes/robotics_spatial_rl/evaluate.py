"""Evaluate a model on the ten spatial benchmarks with a NexCloud inference run, then score and compare.

  E=recipes/robotics_spatial_rl/evaluate.py; R=recipes/robotics_spatial_rl/results
  python -I $E prepare [--xvr-parser PATH]                # free: download sources, build test files + images
  python -I $E run --job rl_... --out $R/mine/final       # price only (free)
  python -I $E run --job rl_... --out $R/mine/final --yes # PAID: answer every item with the RL run's saved model
  python -I $E run --base --out $R/mine/untrained --yes   # PAID: the untrained qwen4-35b-a3b, served directly
  python -I $E score $R/replies/final $R/replies/untrained       # free
  python -I $E compare $R/replies/final $R/replies/untrained     # free: paired differences

`run` starts one inference run (one model, images on), asks every item of the chosen benchmarks (default: all ten;
--bench xvr mmsi ...) and always stops the run, also on errors and Ctrl-C. Settings for every model: greedy
(temperature 0), thinking off, at most 1,024 reply tokens, 8 requests at a time. Replies are saved as they arrive in
<out>/<benchmark>.jsonl ({"id", "reply", "finish_reason"}; "reasoning" only if the server returned thinking text);
running the same command again asks only the items without a reply. A first check asks one item per benchmark and
stops if none comes back as a plain answer.

Run with pinned packages, e.g.
  uv run --no-project --python 3.12 --with pyarrow==26.0.1 --with pillow==13.0.0 --with numpy==2.1.3 \
      --with openai==1.59.7 --with nexcloud==0.4.0 python -I recipes/robotics_spatial_rl/evaluate.py ...
NEXCLOUD_API_KEY (or NEXTRON_API_KEY) must be set for `run`.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gzip
import json
import math
import os
import random
import signal
import sys
import threading
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import benchmarks as B  # noqa: E402

EVAL = HERE / "data" / "eval"
SHIPPED = HERE / "data_shipped"
MODEL = "qwen4-35b-a3b"
CONCURRENCY, ATTEMPTS, REQUEST_TIMEOUT_S = 8, 4, 1800


def test_rows(bench: str) -> list[dict]:
    path = EVAL / f"{bench}.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `evaluate.py prepare` first")
    return [json.loads(x) for x in path.read_bytes().decode("utf-8").split("\n") if x]


def prepare(a) -> None:
    EVAL.mkdir(parents=True, exist_ok=True)
    for bench in a.bench:
        B.download(bench, EVAL / "raw", a.xvr_parser)
        rows = B.build(bench, EVAL / "raw", EVAL, SHIPPED)
        ok, sha = B.write_test_file(bench, rows, EVAL / f"{bench}.jsonl")
        print(f"{bench}: {len(rows):,} rows, {'same as' if ok else 'DIFFERS from'} the reference file"
              + ("" if ok else f" (sha256 {sha})"), flush=True)
        if not ok:
            raise SystemExit("stopping: check the downloaded files")


# ---------------------------------------------------------------- inference
def saved(path: Path) -> dict:
    """Saved replies by id (the last non-error one wins); a half-written last line is dropped."""
    if not path.exists():
        return {}
    lines, out = path.read_bytes().split(b"\n"), {}
    for i, line in enumerate(lines):
        if not line:
            continue
        try:
            r = json.loads(line.decode("utf-8"))
        except ValueError:
            if i != len(lines) - 1:
                raise
            path.write_bytes(b"\n".join(lines[:i]) + (b"\n" if i else b""))
            continue
        if r["id"] not in out or r.get("finish_reason") != "error":
            out[r["id"]] = r
    return out


def ask(llm, msgs: list[dict]) -> dict:
    """One greedy streamed reply; transient failures are retried, then the item is saved as an error."""
    for k in range(ATTEMPTS):
        try:
            content, reasoning, finish = [], [], None
            for ch in llm.chat.completions.create(
                    model="any", messages=msgs, max_tokens=B.MAX_TOKENS, temperature=0.0, stream=True,
                    timeout=REQUEST_TIMEOUT_S, extra_body={"chat_template_kwargs": {"enable_thinking": False}}):
                for c in ch.choices or []:
                    content.append(getattr(c.delta, "content", None) or "")
                    reasoning.append(getattr(c.delta, "reasoning_content", None) or getattr(c.delta, "reasoning", None) or "")
                    finish = c.finish_reason or finish
            out = {"reply": "".join(content), "finish_reason": finish}
            if "".join(reasoning).strip():
                out["reasoning"] = "".join(reasoning)
            return out
        except Exception as e:  # noqa: BLE001
            code = getattr(e, "status_code", None)
            transient = type(e).__name__ in ("APIConnectionError", "APITimeoutError", "RateLimitError",
                                             "InternalServerError", "TimeoutError", "ConnectionError") \
                or (isinstance(code, int) and (code == 429 or code >= 500))
            if not transient or k == ATTEMPTS - 1:
                return {"reply": "", "finish_reason": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"}
            time.sleep(min(60, 5 * 2 ** k))


def answer(llm, bench: str, rows: list[dict], out: Path) -> int:
    """Ask the rows 8 at a time, appending each reply as it arrives; returns how many came back plain."""
    lock, plain = threading.Lock(), 0
    pool = cf.ThreadPoolExecutor(CONCURRENCY)
    try:
        with (out / f"{bench}.jsonl").open("a", encoding="utf-8") as f:
            futs = {pool.submit(lambda r: ask(llm, B.messages(bench, r, EVAL)), r): r for r in rows}
            for n, fut in enumerate(cf.as_completed(futs), 1):
                r, got = futs[fut], fut.result()
                with lock:
                    f.write(json.dumps({"id": r["_meta"]["id"], **got}, ensure_ascii=False) + "\n")
                    f.flush()
                plain += B.status(got) == "ok"
                if n % 200 == 0 or n == len(rows):
                    print(f"  {bench}: {n:,}/{len(rows):,} new replies", flush=True)
    except BaseException:   # Ctrl-C or an error: drop the queued requests now, so the run can be stopped at once
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    return plain


def stop_run(client, run_id, name: str, started_after: float) -> None:
    """Stop the run (signals ignored meanwhile); if start() failed after creating it, find the run made since by its name."""
    sigs = [s for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s is not None]
    old = {s: signal.signal(s, signal.SIG_IGN) for s in sigs}
    try:
        try:
            ids = [run_id] if run_id else [r.id for r in client.inference.list()
                                           if r.name == name and r.created >= started_after
                                           and r.state in ("queued", "starting", "ready")]
        except Exception as e:  # noqa: BLE001
            print(f"!!! could not check the runs ({e}): run `nexcloud inference list` and stop any of yours",
                  flush=True)
            return
        for rid in ids:
            for attempt in range(3):
                try:
                    client.inference.stop(rid)
                    print(f"stopped {rid}", flush=True)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt == 2:
                        print(f"!!! STOP IT BY HAND: nexcloud inference stop {rid}   ({e})", flush=True)
                    time.sleep(5)
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def show_bill(client, run_id: str, out: Path) -> None:
    """Print NexCloud's bill for the stopped run and save it as <out>/billing_<run id>.json (informational only)."""
    try:
        b = client.jobs.billing(run_id)
        (out / f"billing_{run_id}.json").write_text(json.dumps(b.model_dump(), indent=1) + "\n", encoding="utf-8")
        print(f"bill for {run_id} ({b.billing}): charged ${b.charged_credits / 100:.2f} of ${b.held_credits / 100:.2f} "
              f"held; tokens by kind {b.usage_charged}; cents per million {b.token_prices}"
              + ("" if b.billing == "settled" else "; not settled yet, see `nexcloud jobs billing " + run_id + "`"),
              flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"could not read the bill ({type(e).__name__}: {e}); see `nexcloud jobs billing {run_id}`",
              flush=True)


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def run(a) -> None:
    out = Path(a.out)
    todo = {}
    for bench in a.bench:
        rows, done = test_rows(bench), saved(out / f"{bench}.jsonl")
        if set(done) - {r["_meta"]["id"] for r in rows}:
            raise SystemExit(f"{out / bench}.jsonl holds replies to other items; use another --out")
        left = [r for r in rows if B.status(done.get(r["_meta"]["id"])) in ("missing", "error")]
        print(f"{bench}: {len(rows):,} rows, {len(rows) - len(left):,} already answered", flush=True)
        if left:
            todo[bench] = left
    if not todo:
        return
    from nexcloud import NexCloud
    client = NexCloud()
    who = dict(job_id=a.job) if a.job else dict(model=MODEL)
    quote = client.inference.estimate(max_hours=a.max_hours, **who)
    print(f"inference run of {a.job or MODEL}: holds ${(quote.credits or 0) / 100:.2f} for at most {a.max_hours} h; "
          f"token prices (cents per million) {quote.token_prices}", flush=True)
    if quote.credits is None or not quote.enough:
        raise SystemExit("this model cannot be served now, or the balance is too low for the hold shown above")
    if not a.yes:
        print("price only (free). Add --yes to start the run.")
        return
    from openai import OpenAI
    key = os.environ.get("NEXCLOUD_API_KEY") or os.environ["NEXTRON_API_KEY"]   # the SDK's order
    out.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _interrupt)
    run_id, name, started_after = None, f"spatial eval {out.name} {uuid.uuid4().hex[:8]}", time.time() - 60
    try:
        run_id = client.inference.start(max_hours=a.max_hours, idle_timeout=1800, images=True, name=name,
                                        tags=["robotics_spatial_rl"], **who).id
        print(f"started {run_id}; loading the model", flush=True)
        client.inference.wait(run_id, timeout=10800)
        llm = OpenAI(base_url=client.inference.openai_base_url(run_id), api_key=key, max_retries=0)
        first = {b: rows[:1] for b, rows in todo.items()}
        if not sum(answer(llm, b, rows, out) for b, rows in first.items()):
            raise RuntimeError("first check: no plain answer came back; stopping")
        for bench, rows in todo.items():
            answer(llm, bench, rows[1:], out)
    except BaseException:
        print("interrupted or failed; replies so far are saved. Run the same command again to resume.", flush=True)
        raise
    finally:
        stop_run(client, run_id, name, started_after)
        if run_id:
            show_bill(client, run_id, out)


# ---------------------------------------------------------------- scoring
def items(folder: Path, bench: str) -> list[dict] | None:
    path = folder / f"{bench}.jsonl"
    if not path.exists() and path.with_suffix(".jsonl.gz").exists():
        data = gzip.decompress(path.with_suffix(".jsonl.gz").read_bytes()).decode("utf-8")
    elif path.exists():
        data = path.read_bytes().decode("utf-8")
    else:
        return None
    replies = {}
    for r in (json.loads(x) for x in data.split("\n") if x):
        if r["id"] not in replies or r.get("finish_reason") != "error":
            replies[r["id"]] = r
    rows = test_rows(bench)
    missing = [r["_meta"]["id"] for r in rows if r["_meta"]["id"] not in replies]
    if missing:
        print(f"  note: {path.name}: {len(missing):,} items have no reply and count as wrong")
    return B.score_items(bench, rows, replies, EVAL)


def show(bench: str, s: dict) -> str:
    unit = "mean point-in-mask share" if bench.startswith("refspatial") else \
        "questions, both option orders right" if bench in B.CIRCULAR else "accuracy"
    c = s['correct']
    text = f"{s['score']:.2f}% ({int(c) if c == int(c) else c:,}/{s['n']:,} {unit})"
    if "official" in s:
        text += f"; official CV-Bench 2D (mean of ADE20K and COCO) {s['official']:.2f}%"
    if s["not_ok"]:
        text += "; counted wrong: " + ", ".join(f"{k} {v}" for k, v in sorted(s["not_ok"].items()))
    return text


def score(a) -> None:
    for folder in map(Path, a.folders):
        print(folder)
        for bench in a.bench:
            got = items(folder, bench)
            print(f"  {bench:18s} " + ("no replies" if got is None else show(bench, B.summary(bench, got))))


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
        out.update(only_first=b, only_second=c, mcnemar_p=float(f"{p:.3g}"))
    return out


def compare(a) -> None:
    first, second = Path(a.folders[0]), Path(a.folders[1])
    print(f"{first} minus {second}")
    for bench in a.bench:
        x, y = items(first, bench), items(second, bench)
        if x is None or y is None:
            print(f"  {bench:18s} replies missing")
            continue
        assert [i["id"] for i in x] == [i["id"] for i in y]
        print(f"  {bench:18s} {json.dumps(paired([100.0 * i['correct'] for i in x], [100.0 * i['correct'] for i in y]))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="download the benchmarks and build the test files (free)")
    p.add_argument("--xvr-parser", help="local copy of the XVR authors' evaluation/regex_answer_parser.py")
    r = sub.add_parser("run", help="answer the benchmarks with a NexCloud inference run")
    who = r.add_mutually_exclusive_group(required=True)
    who.add_argument("--job", help="the RL run id whose saved model to serve (from train.py)")
    who.add_argument("--base", action="store_true", help=f"the untrained {MODEL}")
    r.add_argument("--out", required=True, help="folder for the replies")
    r.add_argument("--max-hours", type=float, default=4.0)
    r.add_argument("--yes", action="store_true", help="PAID: start the run after the price")
    for name in ("score", "compare"):
        q = sub.add_parser(name)
        q.add_argument("folders", nargs="+" if name == "score" else 2)
    for q in sub.choices.values():
        q.add_argument("--bench", nargs="+", choices=B.ALL, default=B.BENCHMARKS, help="default: all ten")
    a = ap.parse_args()
    {"prepare": prepare, "run": run, "score": score, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
