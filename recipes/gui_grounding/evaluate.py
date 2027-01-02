"""Serve a model on NexCloud, ask every GUI-grounding item at full resolution, score the replies; always stop the run.

  run      PAID with --yes: start an inference run of --job (a fine-tuned model) or --base (the untrained
           qwen4-35b-a3b, served directly), send every item of --eval-file not yet in --out (8 at a time), stop the run
           (also on Ctrl-C or an error), score. Without --yes it prints the run's price. Re-running the same command
           asks only the missing or failed items. --max-hours (default 6) caps the run; the test set takes about 4 h.
  score    Free: per set, the benchmark's official metric (mean over groups for MMBench-GUI L2 and UI-Vision,
           item-weighted elsewhere), item-weighted accuracy, missing and unparseable replies. --exclude drops item ids
           (recipes/gui_grounding/results/ui_vision_overlap_ids.json gives the UI-Vision subsets of results/results.md).
  compare  Free: paired difference A - B per set, with a 95% CI that resamples whole screenshots (10,000 resamples,
           seed 0), an exact McNemar p and Holm-adjusted p over the sets.

How an item is sent: the system prompt, then the ORIGINAL screenshot as a base64 image_url and the instruction;
temperature 0, thinking off (chat_template_kwargs enable_thinking False), streamed; max_tokens = 65,536 -
(min(width x height / 1024, 16,384) + system prompt characters / 2.5 + 400) - 1,024, so no reply is cut short.
Screenshots over 11,000,000 bytes are sent as lossless WebP (pixels checked identical); the endpoint refuses larger
requests.

Scoring: the coordinate of the LAST tool call, on the 0-1000 grid of the whole screenshot, mapped to pixels; correct if
inside the gold box (edges included). A non-click final action (type, key, scroll, drag ...), no coordinate, thinking
text or no reply is a miss. OSWorld-G: polygons point-in-polygon; refusal items correct only for negative coordinates.

From the repository root, with R=recipes/gui_grounding:
  python $R/evaluate.py run --job job_... --out $R/results/full_test.jsonl --yes
  python $R/evaluate.py run --base --out $R/results/base_test.jsonl --yes
  python $R/evaluate.py score $R/results/full_test.jsonl
  python $R/evaluate.py compare $R/results/full_test.jsonl $R/results/base_test.jsonl
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import threading
import signal
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CONCURRENCY = 8
CONTEXT, MARGIN, MAX_IMAGE_TOKENS = 65536, 1024, 16384
WEBP_ABOVE = 11_000_000                 # bytes: larger screenshots are sent as lossless WebP
MAX_SEND_BYTES = 11_460_366             # bytes: larger image requests are refused by the endpoint
ATTEMPTS, REQUEST_TIMEOUT_S = 4, 1800
MAX_CONSECUTIVE_FAILURES = 10
CLICK_ACTIONS = {"left_click", "right_click", "double_click", "triple_click", "middle_click", "mouse_move"}
OFFICIAL_GROUPS = {"mmbench_gui_l2": ("basic", "advanced"), "ui_vision": ("basic", "functional", "spatial")}


# ------------------------------------------------------------------ parsing and scoring --------------------------
_JSON_CALLS = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.S)
_NATIVE_COORD = re.compile(r"<parameter=coordinate>\s*\[?\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]?\s*</parameter>",
                           flags=re.S)
_NATIVE_ACTION = re.compile(r"<parameter=action>\s*([A-Za-z_]+)\s*</parameter>", flags=re.S)


def _parse_json_call(reply: str):
    """('point', (x, y)) or ('box', (x1, y1, x2, y2)) from the last JSON <tool_call>'s arguments.coordinate."""
    blocks = _JSON_CALLS.findall(reply or "")
    if not blocks:
        return None
    try:
        c = json.loads(blocks[-1]).get("arguments", {}).get("coordinate")
    except (json.JSONDecodeError, AttributeError):
        return None
    if not isinstance(c, list) or not all(isinstance(v, (int, float)) for v in c):
        return None
    return ("point", tuple(c)) if len(c) == 2 else ("box", tuple(c)) if len(c) == 4 else None


def final_action(reply: str) -> str | None:
    """The action of the last tool call (JSON arguments.action or Qwen4 <parameter=action>)."""
    acts = []
    blocks = _JSON_CALLS.findall(reply or "")
    if blocks:
        try:
            acts.append(((reply or "").rfind(blocks[-1]), json.loads(blocks[-1]).get("arguments", {}).get("action")))
        except (json.JSONDecodeError, AttributeError):
            pass
    m = list(_NATIVE_ACTION.finditer(reply or ""))
    if m:
        acts.append((m[-1].start(), m[-1].group(1)))
    return max(acts)[1] if acts else None


def parse_primary(reply: str):
    """The predicted point (or box) on the 0-1000 grid, or None (a miss)."""
    p = _parse_json_call(reply)
    if p is None:
        m = _NATIVE_COORD.findall(reply or "")
        p = ("point", (float(m[-1][0]), float(m[-1][1]))) if m else None
    act = final_action(reply)
    if p is not None and act is not None and act not in CLICK_ACTIONS:
        return None
    return p


def _in_polygon(x, y, poly) -> bool:
    xs, ys, inside = poly[0::2], poly[1::2], False
    for k in range(len(xs)):
        x1, y1, x2, y2 = xs[k], ys[k], xs[(k + 1) % len(xs)], ys[(k + 1) % len(xs)]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def hit(parsed, meta: dict) -> int:
    """1 if the parsed point lies in the item's target (meta: size, box, box_type, official), else 0."""
    if parsed is None:
        return 0
    if parsed[0] == "box":
        a, b, c, d = parsed[1]
        pt = ((a + c) / 2, (b + d) / 2)
    else:
        pt = parsed[1]
    w, h = meta["size"]
    x, y = pt[0] / 1000 * w, pt[1] / 1000 * h
    kind = meta.get("box_type", "bbox")
    if kind == "refusal":
        return int(pt[0] < 0 and pt[1] < 0)
    if kind == "polygon":
        return int(_in_polygon(x, y, meta["official"]))
    x1, y1, x2, y2 = meta["box"]
    return int(x1 <= x <= x2 and y1 <= y <= y2)


def is_thinking(r: dict) -> bool:
    return bool(r.get("reasoning")) or "<think>" in (r.get("reply") or "")


def load_rows(path: Path) -> list[dict]:
    rows = [json.loads(x) for x in path.open(encoding="utf-8") if x.strip()]
    ids = [r["_meta"]["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate ids")
    return rows


def latest(path: Path) -> dict[str, dict]:
    """{id: reply record}; append-only files: a later success replaces an earlier failure, never the reverse."""
    out = {}
    for line in path.open(encoding="utf-8", errors="replace") if path.exists() else []:
        try:
            r = json.loads(line)
        except ValueError:
            continue                                     # a partial last line after a crash
        if r["id"] not in out or "error" in out[r["id"]]:
            out[r["id"]] = r
    return out


def hits_of(metas: list[dict], replies: dict) -> dict[str, int]:
    out = {}
    for m in metas:
        r = replies.get(m["id"])
        out[m["id"]] = 0 if r is None or "error" in r or is_thinking(r) else hit(parse_primary(r["reply"]), m)
    return out


def metric(name: str, ids: list[str], hits: dict, groups: dict) -> float:
    """The set's official aggregate: mean of group accuracies (MMBench-GUI L2, UI-Vision), else item-weighted."""
    keys = OFFICIAL_GROUPS.get(name)
    if not keys:
        return 100 * sum(hits[i] for i in ids) / len(ids)
    acc = []
    for k in keys:
        g = [hits[i] for i in ids if groups[i] == k]
        acc.append(100 * sum(g) / len(g))
    return sum(acc) / len(acc)


def _by_set(metas: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for m in metas:
        out.setdefault(m["set"], []).append(m)
    return out


def _metas(eval_file: Path, exclude: Path | None) -> list[dict]:
    drop = set()
    if exclude:
        e = json.loads(exclude.read_text())
        drop = set(e) if isinstance(e, list) else {i for v in e.values() for i in v}
    return [r["_meta"] for r in load_rows(eval_file) if r["_meta"]["id"] not in drop]


def score(path: Path, eval_file: Path, exclude: Path | None = None) -> dict:
    metas, replies = _metas(eval_file, exclude), latest(path)
    extra = set(replies) - {r["_meta"]["id"] for r in load_rows(eval_file)}
    if extra:
        raise ValueError(f"{len(extra)} replies are for items not in {eval_file}, e.g. {sorted(extra)[0]}")
    hits = hits_of(metas, replies)
    groups = {m["id"]: str(m.get("group") or "").lower() for m in metas}
    out = {"file": str(path), "items": len(metas), "sets": {}}
    for name, ms in _by_set(metas).items():
        ids = [m["id"] for m in ms]
        got = [replies[i] for i in ids if i in replies and "error" not in replies[i]]
        out["sets"][name] = {
            "n": len(ids), "official": round(metric(name, ids, hits, groups), 2),
            "item_weighted": round(100 * sum(hits[i] for i in ids) / len(ids), 2),
            "missing_or_failed": len(ids) - len(got), "thinking": sum(is_thinking(r) for r in got),
            "unparseable": sum(parse_primary(r["reply"]) is None for r in got),
            "cut_off": sum(r.get("finish_reason") == "length" for r in got)}
    return out


# ------------------------------------------------------------------ paired comparison ------------------------------
def cluster_bootstrap(name, ids, a, b, groups, clusters, n_boot=10_000, seed=0):
    """Percentile 95% CI of metric(a) - metric(b), resampling screenshots (all items of a drawn screenshot)."""
    import numpy as np
    keys = list(OFFICIAL_GROUPS.get(name, ("_all",)))
    cl = sorted({clusters[i] for i in ids})
    cix = {c: n for n, c in enumerate(cl)}
    st = np.zeros((len(cl), len(keys), 3))
    for i in ids:
        g = keys.index(groups[i]) if name in OFFICIAL_GROUPS else 0
        st[cix[clusters[i]], g] += (a[i], b[i], 1)
    rng, out, C = np.random.default_rng(seed), [], len(cl)
    for s in range(0, n_boot, 500):
        k = min(500, n_boot - s)
        idx = rng.integers(0, C, size=(k, C))
        w = np.zeros((k, C))
        np.add.at(w, (np.repeat(np.arange(k), C), idx.ravel()), 1)
        tot = np.einsum("bc,cgk->bgk", w, st)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = 100 * (tot[:, :, 0] / tot[:, :, 2] - tot[:, :, 1] / tot[:, :, 2]).mean(axis=1)
        out.append(d[~np.isnan(d)])
    v = np.sort(np.concatenate(out))
    m = len(v)
    return [round(float(v[int(0.025 * m)]), 2), round(float(v[max(0, int(0.975 * m) - 1)]), 2)]


def mcnemar_p(a_only: int, b_only: int) -> float:
    n = a_only + b_only
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a_only, b_only) + 1)) / 2 ** n)


def compare(path_a: Path, path_b: Path, eval_file: Path, exclude: Path | None = None) -> dict:
    metas = _metas(eval_file, exclude)
    A, B = hits_of(metas, latest(path_a)), hits_of(metas, latest(path_b))
    groups = {m["id"]: str(m.get("group") or "").lower() for m in metas}
    clusters = {m["id"]: m["image_sha256"] for m in metas}
    out = {"a": str(path_a), "b": str(path_b), "sets": {}}
    for name, ms in _by_set(metas).items():
        ids = [m["id"] for m in ms]
        ao, bo = sum(A[i] and not B[i] for i in ids), sum(B[i] and not A[i] for i in ids)
        ma, mb = metric(name, ids, A, groups), metric(name, ids, B, groups)
        out["sets"][name] = {"n": len(ids), "a": round(ma, 2), "b": round(mb, 2), "diff": round(round(ma, 2) - round(mb, 2), 2),
                             "ci95_screenshots": cluster_bootstrap(name, ids, A, B, groups, clusters),
                             "a_only": ao, "b_only": bo, "mcnemar_p": mcnemar_p(ao, bo)}
    order = sorted(out["sets"], key=lambda k: out["sets"][k]["mcnemar_p"])
    run = 0.0
    for r, k in enumerate(order):                       # Holm step-down over the sets
        run = max(run, min(1.0, (len(order) - r) * out["sets"][k]["mcnemar_p"]))
        out["sets"][k]["holm_p"] = run
    return out


# ------------------------------------------------------------------ requests --------------------------------------
def image_part(path: Path) -> tuple[dict, bool]:
    """The screenshot as an image_url part; files over WEBP_ABOVE bytes are re-encoded as lossless WebP."""
    from PIL import Image
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        if im.getexif().get(0x0112) not in (None, 1):
            raise ValueError(f"{path}: EXIF orientation")
        if len(raw) <= WEBP_ABOVE:
            mime = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}.get(im.format, "image/png")
            data, webp = raw, False
        else:
            rgb = im.convert("RGBA") if im.mode in ("RGBA", "LA", "PA", "P") else im.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="WEBP", lossless=True, quality=100, method=4, exact=True)
            data, mime, webp = buf.getvalue(), "image/webp", True
            with Image.open(io.BytesIO(data)) as w:
                if w.size != im.size or w.convert(rgb.mode).tobytes() != rgb.tobytes():
                    raise ValueError(f"{path}: WebP not pixel-identical")
    if len(data) > MAX_SEND_BYTES:
        raise ValueError(f"{path}: {len(data)} bytes to send, above {MAX_SEND_BYTES}")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode()}}, webp


def max_tokens_for(row: dict) -> int:
    w, h = row["_meta"]["size"]
    est = min(w * h / 1024, MAX_IMAGE_TOKENS) + len(row["messages"][0]["content"]) / 2.5 + 400
    return int(CONTEXT - est - MARGIN)


def build_request(row: dict, base: Path) -> tuple[list[dict], dict, bool]:
    """(messages, sampling settings, sent as WebP) for one evaluation row."""
    msgs, webp = [], False
    for m in row["messages"]:
        if isinstance(m["content"], str):
            msgs.append({"role": m["role"], "content": m["content"]})
            continue
        parts = []
        for p in m["content"]:
            if p["type"] == "image":
                part, webp = image_part(base / p["image"])
                parts.append(part)
            else:
                parts.append({"type": "text", "text": p["text"]})
        msgs.append({"role": m["role"], "content": parts})
    settings = {"max_tokens": max_tokens_for(row), "temperature": 0.0,
                "chat_template_kwargs": {"enable_thinking": False}, "stream": True}
    return msgs, settings, webp


def _transient(e: Exception) -> bool:
    if type(e).__name__ in ("APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError",
                            "TimeoutError", "ConnectionError"):
        return True
    code = getattr(e, "status_code", None)
    return isinstance(code, int) and (code == 429 or code >= 500)


def ask(llm, row: dict, base: Path, stop: threading.Event) -> dict:
    """One item: streamed greedy request, retried on transient errors (5, 10, 20 s)."""
    out = {"id": row["_meta"]["id"]}
    try:
        msgs, s, webp = build_request(row, base)
        out.update(sent={k: v for k, v in s.items()}, webp=webp)
        for k in range(ATTEMPTS):
            if stop.is_set():
                out["error"] = "stopped"
                return out
            try:
                content, reasoning, finish, usage = [], [], None, None
                for ch in llm.chat.completions.create(
                        model="any", messages=msgs, max_tokens=s["max_tokens"], temperature=s["temperature"],
                        stream=True, stream_options={"include_usage": True}, timeout=REQUEST_TIMEOUT_S,
                        extra_body={"chat_template_kwargs": s["chat_template_kwargs"]}):
                    usage = getattr(ch, "usage", None) or usage
                    for c in ch.choices or []:
                        content.append(getattr(c.delta, "content", None) or "")
                        d = c.delta
                        reasoning.append(getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None) or "")
                        finish = c.finish_reason or finish
                out.update(reply="".join(content), reasoning="".join(reasoning) or None, finish_reason=finish,
                           prompt_tokens=getattr(usage, "prompt_tokens", None),
                           completion_tokens=getattr(usage, "completion_tokens", None))
                return out
            except Exception as e:  # noqa: BLE001
                if not _transient(e) or k == ATTEMPTS - 1:
                    raise
                stop.wait(min(60, 5 * 2 ** k))
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    return out


# ------------------------------------------------------------------ run ------------------------------------------
MODEL = "qwen4-35b-a3b"


def answer_all(llm, rows: list[dict], base: Path, out: Path, sha: str, deadline: float,
               concurrency: int = CONCURRENCY) -> None:
    """Send every row, append each reply to out; stop early after 10 failures in a row or at the deadline."""
    stop, lock, t0, state = threading.Event(), threading.Lock(), time.time(), {"n": 0, "fails": 0}

    def work(row):
        if stop.is_set() or time.time() > deadline:
            return
        item = {**ask(llm, row, base, stop), "eval_sha": sha}
        with lock:
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            state["n"] += 1
            state["fails"] = state["fails"] + 1 if "error" in item else 0
            if state["fails"] >= MAX_CONSECUTIVE_FAILURES:
                stop.set()
            if state["n"] % 200 == 0 or state["n"] == len(rows):
                print(f"{state['n']}/{len(rows)} answered, {(time.time() - t0) / state['n']:.2f} s per item", flush=True)
    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        list(pool.map(work, rows))
    finally:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
    if state["fails"] >= MAX_CONSECUTIVE_FAILURES:
        raise RuntimeError(f"{state['fails']} requests failed in a row; see the last lines of {out}")


def stop_run(client, run_id: str | None, name: str) -> None:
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


def evaluate(client, job_id: str | None, eval_file: Path, out: Path, *, yes: bool = False, max_hours: float = 6.0,
             concurrency: int = CONCURRENCY, limit: int | None = None) -> None:
    """Serve job_id (or the base model if None), answer every item of eval_file not yet in out, always stop."""
    from openai import OpenAI
    rows = load_rows(eval_file)[:limit] if limit else load_rows(eval_file)
    sha = hashlib.sha256(eval_file.read_bytes()).hexdigest()[:12]
    previous = latest(out)
    if any(r.get("eval_sha", sha) != sha for r in previous.values()):
        raise SystemExit(f"{out} holds replies to another eval file; use another --out")
    done = {i for i, r in previous.items() if "error" not in r}
    todo = [r for r in rows if r["_meta"]["id"] not in done]
    print(f"{len(rows)} items, {len(done)} already answered, {len(todo)} to ask", flush=True)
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
    run_id, name = None, f"gui eval {eval_file.stem} {uuid.uuid4().hex[:8]}"
    try:
        kw = dict(max_hours=max_hours, idle_timeout=1800, images=True, name=name, tags=["gui_grounding"])
        run_id = (client.inference.start(job_id=job_id, **kw) if job_id else client.inference.start(model=MODEL, **kw)).id
        print(f"started {run_id}; loading the model", flush=True)
        client.inference.wait(run_id)
        key = os.environ.get("NEXCLOUD_API_KEY") or os.environ["NEXTRON_API_KEY"]   # the SDK's order
        llm = OpenAI(base_url=client.inference.openai_base_url(run_id), api_key=key, max_retries=0)
        answer_all(llm, todo, eval_file.parent, out, sha, time.time() + max_hours * 3600 - 900, concurrency)
    except BaseException:
        print("interrupted or failed; replies so far are saved. Run the same command again to resume.", flush=True)
        raise
    finally:
        stop_run(client, run_id, name)
    left = len(todo) - len({i for i, r in latest(out).items() if "error" not in r} - done)
    if left:
        print(f"{left} items without a reply; run the same command again to ask them")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the GUI-grounding items through an inference run; score.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="PAID with --yes: serve a model and ask every item")
    who = r.add_mutually_exclusive_group(required=True)
    who.add_argument("--job", help="a fine-tuned job whose model is ready (train.py prints it)")
    who.add_argument("--base", action="store_true", help="the untrained qwen4-35b-a3b")
    r.add_argument("--eval-file", default="recipes/gui_grounding/data/gui/test.jsonl")
    r.add_argument("--out", required=True, help="replies file (JSONL); re-running resumes it")
    r.add_argument("--max-hours", type=float, default=6.0, help="the run stops itself after this")
    r.add_argument("--concurrency", type=int, default=CONCURRENCY)
    r.add_argument("--limit", type=int, help="first N items only (a cheap first check)")
    r.add_argument("--yes", action="store_true", help="PAID: start the inference run after the price check")
    s = sub.add_parser("score", help="free")
    s.add_argument("replies", nargs="+")
    s.add_argument("--eval-file", default="recipes/gui_grounding/data/gui/test.jsonl")
    s.add_argument("--exclude", help="JSON list (or {name: list}) of item ids to leave out")
    c = sub.add_parser("compare", help="free: paired A - B")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--eval-file", default="recipes/gui_grounding/data/gui/test.jsonl")
    c.add_argument("--exclude")
    a = ap.parse_args()
    ex = Path(a.exclude) if getattr(a, "exclude", None) else None
    if a.cmd == "run":
        from nexcloud import NexCloud
        evaluate(NexCloud(), a.job, Path(a.eval_file), Path(a.out), yes=a.yes, max_hours=a.max_hours,
                 concurrency=a.concurrency, limit=a.limit)
        if a.yes and not a.limit:
            print(json.dumps(score(Path(a.out), Path(a.eval_file)), indent=1))
    elif a.cmd == "score":
        for f in a.replies:
            print(json.dumps(score(Path(f), Path(a.eval_file), ex), indent=1))
    else:
        print(json.dumps(compare(Path(a.a), Path(a.b), Path(a.eval_file), ex), indent=1))


if __name__ == "__main__":
    main()
