"""Serve a model on NexCloud, ask every Perception Test question with its clip's frames, score; always stop the run.

  run      PAID with --yes: start an inference run of --job (a fine-tuned model) or --base (the untrained
           qwen3.8-27b), send every question of --eval-file not yet answered in --out, stop the run (also on Ctrl-C
           or an error), score. Without --yes it prints the run's price. Re-running the same command asks only the
           missing questions.
  score    Free: accuracy with a 95% CI, unreadable replies, mean prompt tokens, accuracy per question area and, when
           the training file is present, on the questions whose text does not occur in training.
  compare  Free: paired difference A - B, overall and per area, with 95% CIs.

How a question is sent: the evaluation row's user turn, each frame as a base64 JPEG `image_url` part in order, then
the question text, through the run's OpenAI-compatible chat endpoint; temperature 0, max_tokens 32, thinking off,
8 requests in flight.

Scoring (three options, A/B/C): a reply is read, in this order, as (1) a bare letter ("A", "(A)", "A.", "A)", "A:"),
(2) exactly one option's text (case, spaces and a final "." ignored), (3) a letter followed by ".", ")", ":", a space
or the end ("B. no"). Anything else is unreadable and counts as wrong. Confidence intervals resample whole clips
(the questions of one clip move together): percentile bootstrap, 10,000 draws, seed 15.

From the repository root, with R=recipes/multimodal_videoqa:
  python $R/evaluate.py run --job job_... --out $R/results/full_test.jsonl --yes
  python $R/evaluate.py run --base --out $R/results/base_test.jsonl --yes
  python $R/evaluate.py score $R/results/full_test.jsonl
  python $R/evaluate.py compare $R/results/full_test.jsonl $R/results/lora_test.jsonl
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import signal
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MODEL = "qwen3.8-27b"
DATA = "recipes/multimodal_videoqa/data"
EVAL_FILE, TRAIN_FILE = f"{DATA}/test_16f.jsonl", f"{DATA}/train_16f.jsonl"
LETTERS = "ABC"
MAX_TOKENS, CONCURRENCY = 32, 8
SEED, DRAWS = 15, 10_000
RETRY_WAITS_S = (2, 4, 8, 16, 30, 30, 30)        # 5xx and timeouts; a 4xx is not retried
NO_RETRY_STATUS = (400, 401, 403, 404, 413, 422)
MAX_FAILURES_IN_A_ROW = 10


# ------------------------------------------------------------------ parsing and scoring --------------------------
BARE_LETTER = re.compile(r"^\(?([ABC])[.):]?\s*$")
PREFIX_LETTER = re.compile(r"^\(?([ABC])(?:[\.\):]|\s|$)")


def parse_choice(reply: str, options: list[str]) -> str | None:
    r = (reply or "").strip()
    m = BARE_LETTER.match(r)
    if m:
        return m.group(1)
    norm = lambda s: re.sub(r"\s+", " ", s.strip().strip(".").lower())
    exact = [LETTERS[i] for i, o in enumerate(options) if norm(o) == norm(r)]
    if len(exact) == 1:
        return exact[0]
    m = PREFIX_LETTER.match(r)
    return m.group(1) if m else None


def load_rows(path) -> list[dict]:
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    ids = [r["_meta"]["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise SystemExit(f"{path}: duplicate question ids")
    return rows


def question_text(row: dict) -> str:
    return row["messages"][0]["content"][-1]["text"]


def load_replies(path, rows) -> dict[str, dict]:
    """The last row per question id (a resumed run appends); ids not in the evaluation file fail."""
    ids, last = {r["_meta"]["id"] for r in rows}, {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            d = json.loads(line)
            if d["id"] not in ids:
                raise SystemExit(f"{path}: id {d['id']!r} is not in the evaluation file")
            last[d["id"]] = d
    return last


def correct(rows, replies) -> list[int]:
    """1 if the question's reply parses to its answer; a missing or failed reply counts as wrong."""
    return [int(parse_choice((replies.get(r["_meta"]["id"]) or {}).get("reply", ""), r["_meta"]["options"])
                == r["_meta"]["answer"]) for r in rows]


def clip_ci(ids: list[str], a: list[int], b: list[int] | None = None) -> list[float]:
    """95% percentile CI, in points, of accuracy(a), or of accuracy(a) - accuracy(b), resampling clips."""
    import numpy as np
    clip = [i.split("/")[1] for i in ids]
    uniq = sorted(set(clip))
    index = {c: k for k, c in enumerate(uniq)}
    sa, sb, n = np.zeros(len(uniq)), np.zeros(len(uniq)), np.zeros(len(uniq))
    for c, x, y in zip(clip, a, b or [0] * len(a)):
        sa[index[c]] += x
        sb[index[c]] += y
        n[index[c]] += 1
    pick = np.random.default_rng(SEED).integers(0, len(uniq), size=(DRAWS, len(uniq)))
    stat = 100 * (sa[pick].sum(1) - sb[pick].sum(1)) / n[pick].sum(1)
    return [round(float(np.percentile(stat, 2.5)), 2), round(float(np.percentile(stat, 97.5)), 2)]


def pct(v) -> float:
    return round(100 * sum(v) / len(v), 2)


def score(rows, replies, train_texts: set | None) -> dict:
    ids = [r["_meta"]["id"] for r in rows]
    ok = correct(rows, replies)
    got = [replies.get(i) for i in ids]
    unreadable = sum(1 for r, g in zip(rows, got)
                     if parse_choice((g or {}).get("reply", ""), r["_meta"]["options"]) is None)
    pt = [g["prompt_tokens"] for g in got if g and g.get("prompt_tokens")]
    out = {"questions": len(ids), "clips": len({i.split("/")[1] for i in ids}), "accuracy": pct(ok),
           "ci95": clip_ci(ids, ok), "unreadable_pct": round(100 * unreadable / len(ids), 2),
           "missing_or_failed": sum(1 for g in got if not g or g.get("error")),
           "prompt_tokens_mean": round(sum(pt) / len(pt), 1) if pt else None, "by_area": {}}
    for area in sorted({r["_meta"]["area"] for r in rows}):
        v = [x for r, x in zip(rows, ok) if r["_meta"]["area"] == area]
        out["by_area"][area] = {"n": len(v), "accuracy": pct(v)}
    if train_texts is not None:
        v = [x for r, x in zip(rows, ok) if question_text(r) not in train_texts]
        out["unseen_in_training"] = {"n": len(v), "accuracy": pct(v)}
    return out


def compare(rows, A, B) -> dict:
    def diff(sub):
        ids = [r["_meta"]["id"] for r in sub]
        a, b = correct(sub, A), correct(sub, B)
        return {"n": len(ids), "accuracy_a": pct(a), "accuracy_b": pct(b),
                "a_minus_b": round(100 * (sum(a) - sum(b)) / len(a), 2), "ci95": clip_ci(ids, a, b)}
    out = {"all": diff(rows)}
    for area in sorted({r["_meta"]["area"] for r in rows}):
        out[area] = diff([r for r in rows if r["_meta"]["area"] == area])
    return out


# ------------------------------------------------------------------ run ------------------------------------------
def to_chat(row: dict, base: Path) -> list[dict]:
    parts = []
    for p in row["messages"][0]["content"]:
        if p["type"] == "image":
            data = (base / p["image"]).read_bytes()
            parts.append({"type": "image_url",
                          "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode()}})
        else:
            parts.append({"type": "text", "text": p["text"]})
    return [{"role": "user", "content": parts}]


def ask(http, url: str, row: dict, base: Path, stop: threading.Event) -> dict:
    """Encode this question's frames here, in the worker, so only the requests in flight hold images in memory."""
    if stop.is_set():
        return {"error": "stopped"}
    body = {"model": "any", "messages": to_chat(row, base), "max_tokens": MAX_TOKENS, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    err = None
    for k in range(len(RETRY_WAITS_S) + 1):
        if stop.is_set():
            return {"error": "stopped"}
        try:
            r = http.post(url, json=body, timeout=120)
            if r.status_code == 200:
                out = r.json()
                return {"reply": out["choices"][0]["message"].get("content") or "",
                        "finish_reason": out["choices"][0].get("finish_reason"),
                        "prompt_tokens": (out.get("usage") or {}).get("prompt_tokens")}
            err = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code in NO_RETRY_STATUS:
                break
        except Exception as e:  # noqa: BLE001  (timeouts, dropped connections)
            err = f"{type(e).__name__}: {str(e)[:200]}"
        if k < len(RETRY_WAITS_S):
            stop.wait(RETRY_WAITS_S[k])
    return {"error": err}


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
                        print(f"!!! STOP IT BY HAND: nexcloud inference stop {rid}   ({e})", flush=True)
                    time.sleep(5)
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def evaluate(client, job_id, eval_file: Path, out: Path, *, yes=False, max_hours=2.0) -> None:
    import httpx
    rows = load_rows(eval_file)
    done = {i for i, d in (load_replies(out, rows) if out.exists() else {}).items() if not d.get("error")}
    todo = [r for r in rows if r["_meta"]["id"] not in done]
    for r in todo:                                    # every frame present and a JPEG before anything is paid for
        for p in r["messages"][0]["content"]:
            if p["type"] == "image":
                with open(eval_file.parent / p["image"], "rb") as f:
                    if f.read(3) != b"\xff\xd8\xff":
                        raise SystemExit(f"not a JPEG: {p['image']}")
    print(f"{len(rows):,} questions, {len(done):,} already answered", flush=True)
    if not todo:
        return
    quote = (client.inference.estimate(job_id=job_id, max_hours=max_hours) if job_id
             else client.inference.estimate(model=MODEL, max_hours=max_hours))
    print(f"inference run of {job_id or MODEL}: holds ${(quote.credits or 0) / 100:.2f} for at most {max_hours} h; "
          f"token prices (cents per million) {quote.token_prices}")
    if not yes:
        print("price only (free). Add --yes to start the run.")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _interrupt)
    run_id, name = None, f"videoqa eval {eval_file.stem} {uuid.uuid4().hex[:8]}"
    stop = threading.Event()
    pool = ThreadPoolExecutor(max_workers=CONCURRENCY)
    try:
        kw = dict(max_hours=max_hours, idle_timeout=1800, images=True, name=name, tags=["multimodal_videoqa"])
        run = client.inference.start(job_id=job_id, **kw) if job_id else client.inference.start(model=MODEL, **kw)
        run_id = run.id
        print(f"started {run_id}; loading the model", flush=True)
        client.inference.wait(run_id, timeout=3600)
        url = client.inference.openai_base_url(run_id) + "/chat/completions"
        failures = 0
        key = os.environ.get("NEXCLOUD_API_KEY") or os.environ["NEXTRON_API_KEY"]   # the SDK's order
        with httpx.Client(headers={"Authorization": f"Bearer {key}"}) as http, \
                out.open("a", encoding="utf-8") as f:
            futures = {pool.submit(ask, http, url, r, eval_file.parent, stop): r for r in todo}
            for k, fut in enumerate(as_completed(futures), 1):
                item = {"id": futures[fut]["_meta"]["id"], **fut.result()}
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
                failures = failures + 1 if item.get("error") else 0
                if failures >= MAX_FAILURES_IN_A_ROW:
                    raise RuntimeError(f"{failures} requests failed in a row (last: {item['error']})")
                if k % 250 == 0 or k == len(todo):
                    print(f"  {k:,}/{len(todo):,} answered", flush=True)
    except BaseException:
        print("interrupted or failed; replies so far are saved. Run the same command again to resume.", flush=True)
        raise
    finally:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        stop_run(client, run_id, name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the video questions through an inference run; score.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="PAID with --yes: serve a model and ask every question")
    who = r.add_mutually_exclusive_group(required=True)
    who.add_argument("--job", help="a fine-tuned job (train.py prints it)")
    who.add_argument("--base", action="store_true", help="the untrained qwen3.8-27b")
    r.add_argument("--eval-file", default=EVAL_FILE)
    r.add_argument("--out", required=True, help="replies file (JSONL); re-running resumes it")
    r.add_argument("--max-hours", type=float, default=2.0, help="the run stops itself after this")
    r.add_argument("--yes", action="store_true", help="PAID: start the inference run after the price check")
    s = sub.add_parser("score", help="free")
    s.add_argument("replies", nargs="+")
    s.add_argument("--eval-file", default=EVAL_FILE)
    s.add_argument("--train-file", default=TRAIN_FILE, help="for the unseen-question subset (skipped if absent)")
    c = sub.add_parser("compare", help="free: paired A - B")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--eval-file", default=EVAL_FILE)
    a = ap.parse_args()
    rows = load_rows(a.eval_file)
    if a.cmd == "run":
        from nexcloud import NexCloud
        evaluate(NexCloud(), a.job, Path(a.eval_file), Path(a.out), yes=a.yes, max_hours=a.max_hours)
        if a.yes:
            print(json.dumps(score(rows, load_replies(a.out, rows), None), indent=1))
    elif a.cmd == "score":
        train = ({question_text(json.loads(x)) for x in open(a.train_file, encoding="utf-8") if x.strip()}
                 if Path(a.train_file).exists() else None)
        for f in a.replies:
            print(json.dumps({"file": f, **score(rows, load_replies(f, rows), train)}, indent=1))
    else:
        A, B = load_replies(a.a, rows), load_replies(a.b, rows)
        print(json.dumps({"a": a.a, "b": a.b, "a_minus_b": compare(rows, A, B)}, indent=1))


if __name__ == "__main__":
    main()
