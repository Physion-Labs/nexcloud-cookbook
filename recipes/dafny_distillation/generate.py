"""Teacher answers for distillation: the fine-tuned teacher answers every gold training task, Dafny keeps the good ones.

Why: the student (a small model) learns from the gold answers plus a second, verified answer written by the teacher
(the 27B model fine-tuned on the gold data). This script makes those teacher answers. The answers the reference run
used ship in data_shipped/teacher_answers.jsonl.gz, so you can skip this step (it took about 12.6 hours).

Steps (run from the repository root; data.py must have run first; files go to the data/ folder next to this script):
  sample   PAID with --yes (without it: price quote only, free). Starts an inference run of the teacher job and
           asks every task of data/gold_train_tasks.jsonl 4 times (K = 4):
             try 0     greedy: temperature 0, n 1
             tries 1-3 ONE request: n 3, temperature 0.8, top_p 0.95 (the API refuses n > 1 at temperature 0)
           max_tokens 4,096, no system prompt (the prompt is the task's user turn exactly as trained), 64 tasks per
           request. Writes one line per task to data/teacher_gen/replies.jsonl (replies, finish reasons, tokens
           per reply) and the run's billed time and tokens to data/teacher_gen/runs.json. Resumable: run the same
           command again. The run is stopped when all tasks are answered, on any error and on Ctrl-C. Thinking
           output (a non-empty `reasoning` field or any "<think>" in a reply) stops it.
  score    free, needs Docker and the checker image (`python recipes/dafny_distillation/evaluate.py build-image`): checks
           every try with the Dafny 4.11.0 checker of evaluate.py. Each verdict is appended to
           data/teacher_gen/tries.verdicts.jsonl as it finishes, keyed by try and a hash of the reply text, so a
           stopped run resumes where it was (--fresh starts over) and a changed reply is checked again.
           Sandbox (infra) errors are retried; if any remain the script stops instead of counting them as fails.
           Writes data/teacher_gen/tries.scored.jsonl in task order.
  select   free, needs Docker: canonical answer per task = the LOWEST try that verified (try 0 first), written as
           json.dumps([helpers, code]) of the fragments the checker extracted; every canonical answer is checked
           again exactly as written (data/teacher_gen/recheck.verdicts.jsonl, same resume rules). Gate: more than 1 % of canonical answers failing the re-check stops the script, nothing is written. A task
           keeps its teacher answer only if the re-check passes and the answer differs from the gold answer after
           whitespace normalisation (identical answers are not duplicated). Writes
           data/teacher_answers.jsonl, the same format as data_shipped/teacher_answers.jsonl.gz.
  Then: python recipes/dafny_distillation/data.py student --teacher-answers recipes/dafny_distillation/data/teacher_answers.jsonl

  python recipes/dafny_distillation/generate.py sample --job job_...                      # price quote only
  python recipes/dafny_distillation/generate.py sample --job job_... --max-hours 20 --yes  # PAID
  python recipes/dafny_distillation/generate.py score
  python recipes/dafny_distillation/generate.py select

The reference run kept 15,102 teacher answers on these 27,651 tasks. Sampling is not deterministic, so a new run gives a
similar, not identical, set.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as E  # noqa: E402  (same checker, sandbox and run helpers as the evaluation)
from data import LICENCE, norm_ws  # noqa: E402

DATA = HERE / "data"
K, CHUNK, MAX_TOKENS = 4, 64, 4096
GREEDY = dict(n=1, temperature=0)
SAMPLED = dict(n=3, temperature=0.8, top_p=0.95)
RECHECK_MAX_FAIL = 0.01      # stop if more canonical answers fail the re-check
INFRA_ROUNDS = 3             # extra passes over sandbox errors before giving up


def same_answer(a: list, b: list) -> bool:
    """Same answer: equal after collapsing whitespace in each fragment."""
    return [norm_ws(x) for x in a] == [norm_ws(x) for x in b]


def thinking(s) -> bool:
    """Thinking output: a non-empty reasoning field, or "<think>" anywhere in the text."""
    return bool((getattr(s, "reasoning", None) or "").strip()) or "<think>" in (s.text or "")


def tasks(data: Path) -> list[dict]:
    return E.load_rows(data / "gold_train_tasks.jsonl")


def _h(text) -> str:
    return hashlib.sha256((text if isinstance(text, str) else "\0none").encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------ sample (inference run) ------------------------
def _call(live, prompts, kw, attempts=3):
    """One sample request; retries other failures (a time-out stops: run the command again to resume), and the
    last attempt sends the prompts in two halves."""
    for attempt in range(1, attempts + 1):
        try:
            if attempt < attempts or len(prompts) < 2:
                return list(live.sample(prompts, max_tokens=MAX_TOKENS, timeout=E.SAMPLE_TIMEOUT, **kw))
            half = len(prompts) // 2
            return [g for part in (prompts[:half], prompts[half:])
                    for g in live.sample(part, max_tokens=MAX_TOKENS, timeout=E.SAMPLE_TIMEOUT, **kw)]
        except TimeoutError:
            raise   # the batch may still be generating on the run: resending it would run it twice
        except Exception as e:  # noqa: BLE001
            print(f"  sample failed (attempt {attempt}/{attempts}): {type(e).__name__}: {str(e)[:120]}", flush=True)
            if attempt == attempts:
                raise
            time.sleep(10 * attempt)


def _save_run(path: Path, runs: dict, client, run_id: str, bill: bool = False) -> None:
    try:
        r = client.inference.get(run_id)
        runs[run_id].update(billable_seconds=r.billable_seconds, gpus=r.gpus, state=r.state,
                            usage=getattr(r, "usage", None))
    except Exception as e:  # noqa: BLE001  (bookkeeping only; never stop the run for it)
        print(f"  note: could not read the run's billed time ({type(e).__name__})", flush=True)
    if bill:  # once, after the run is stopped: NexCloud's bill for it (None, with a note, if it cannot be read)
        got = E.run_billing(client, run_id)
        if got is not None:
            runs[run_id]["billing"] = got
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(runs, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)


def sample(client, job_id: str, data: Path, *, yes: bool, max_hours: float) -> None:
    rows = tasks(data)
    out = data / "teacher_gen" / "replies.jsonl"
    runs_path = data / "teacher_gen" / "runs.json"
    done = E.saved(out)
    if [d["id"] for d in done] != [r["id"] for r in rows[:len(done)]]:
        raise SystemExit(f"{out} holds replies to other tasks; move it away")
    print(f"{len(rows):,} tasks x {K} tries, {len(done):,} tasks already answered", flush=True)
    if len(done) >= len(rows):
        return
    quote = client.inference.estimate(job_id=job_id, max_hours=max_hours)
    print(f"price quote: inference run of {job_id} holds ${(quote.credits or 0) / 100:.2f} for at most "
          f"{max_hours} h; token prices (cents per million) {quote.token_prices}")
    if not yes:
        print("price only (free). Add --yes to start the run.")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    runs = json.loads(runs_path.read_text(encoding="utf-8")) if runs_path.exists() else {}
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, E._interrupt)
    run_id, name = None, f"dafny teacher answers {uuid.uuid4().hex[:8]}"
    try:
        run = client.inference.start(job_id=job_id, max_hours=max_hours, idle_timeout=E.IDLE_TIMEOUT, name=name,
                                     tags=["dafny_distillation"])
        run_id = run.id
        runs[run_id] = {"job_id": job_id, "tasks": 0, "requests": 0, "replies": 0, "completion_tokens": 0}
        print(f"started {run_id}; loading the model", flush=True)
        client.inference.wait(run_id, timeout=3600)
        with client.inference.connect(run_id) as live, out.open("a", encoding="utf-8") as f:
            for start in range(len(done), len(rows), CHUNK):
                chunk = rows[start:start + CHUNK]
                prompts = [r["messages"] for r in chunk]
                greedy = _call(live, prompts, GREEDY)
                sampled = _call(live, prompts, SAMPLED)
                if len(greedy) != len(chunk) or len(sampled) != len(chunk):
                    raise RuntimeError(f"got {len(greedy)}/{len(sampled)} replies for {len(chunk)} prompts")
                lines = []
                for r, g, s in zip(chunk, greedy, sampled):
                    tries = [g[0]] + list(s)
                    if len(tries) != K:
                        raise RuntimeError(f"{r['id']}: {len(tries)} tries, expected {K}")
                    if any(thinking(t) for t in tries):
                        raise RuntimeError(f"{r['id']}: thinking output; the run is stopped (check the template)")
                    toks = [t.tokens for t in tries]
                    lines.append(json.dumps({"id": r["id"], "replies": [t.text or "" for t in tries],
                                             "finish_reasons": [t.finish_reason for t in tries],
                                             "completion_tokens": toks, "run_id": run_id},
                                            ensure_ascii=False) + "\n")
                    runs[run_id]["completion_tokens"] += sum(x or 0 for x in toks)
                f.write("".join(lines))
                f.flush()
                done += chunk
                ru = runs[run_id]
                ru["tasks"] += len(chunk)
                ru["requests"] += 2
                ru["replies"] += K * len(chunk)
                _save_run(runs_path, runs, client, run_id)
                print(f"  {len(done):,}/{len(rows):,} tasks answered; this run "
                      f"{ru.get('billable_seconds', 0) / 3600:.2f} h billable, {ru['completion_tokens']:,} "
                      f"completion tokens", flush=True)
    except BaseException:
        print("interrupted or failed; replies so far are saved. Run the same command again to resume.", flush=True)
        raise
    finally:
        E.stop_run(client, run_id, name)
        if run_id:
            _save_run(runs_path, runs, client, run_id, bill=True)


# ------------------------------------------------------------------ score and select (Docker) ----------------------
def check_many(work: list[tuple[str, dict, str | None]], log: Path, workers: int, fresh: bool) -> dict:
    """Check (key, item, reply) with evaluate.check_one; append each verdict to `log` as it finishes.

    A logged verdict is reused only if its key AND reply hash match and it has no infra error, so a changed reply
    is checked again. Sandbox errors get INFRA_ROUNDS more passes; any left stop the script (never a fail)."""
    log.parent.mkdir(parents=True, exist_ok=True)
    if fresh and log.exists():
        log.unlink()
    want = {k: _h(rep) for k, _, rep in work}
    done = {}
    for d in E.saved(log):
        if want.get(d["key"]) == d["h"] and not d.get("infra_error"):
            done[d["key"]] = d
    for rnd in range(INFRA_ROUNDS + 1):
        todo = [(k, it, rep) for k, it, rep in work if k not in done]
        if not todo:
            break
        print(f"{len(work):,} checks, {len(done):,} done, {len(todo):,} to run with {workers} workers"
              + (f" (sandbox-error retry {rnd})" if rnd else ""), flush=True)
        with log.open("a", encoding="utf-8") as f, cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(E.check_one, {**it, "id": k}, rep): k for k, it, rep in todo}
            for n, fut in enumerate(cf.as_completed(futs), 1):
                k = futs[fut]
                d = {"key": k, "h": want[k], **fut.result()}
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                f.flush()
                if not d.get("infra_error"):
                    done[k] = d
                if n % 200 == 0 or n == len(todo):
                    print(f"  {n:,}/{len(todo):,} checked", flush=True)
    left = [k for k, _, _ in work if k not in done]
    if left:
        sys.exit(f"{len(left):,} checks still hit sandbox errors (e.g. {left[:3]}); fix Docker and run again "
                 "(finished verdicts are kept)")
    return done


def _write(path: Path, recs: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for d in recs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _need_image():
    if subprocess.run(["docker", "image", "inspect", E.IMAGE], capture_output=True).returncode != 0:
        sys.exit(f"Docker image {E.IMAGE} not found: run `evaluate.py build-image` first")


def _items(rows) -> dict:
    return {r["id"]: {k: v for k, v in r.items() if k not in ("messages", "gold")} for r in rows}


def _replies(data: Path) -> dict:
    return {d["id"]: d["replies"] for d in E.load_rows(data / "teacher_gen" / "replies.jsonl")}


def score(data: Path, workers: int, fresh: bool) -> None:
    _need_image()
    rows, reps = tasks(data), _replies(data)
    if len(reps) < len(rows):
        print(f"note: {len(rows) - len(reps):,} tasks have no replies yet (scored as fails)", flush=True)
    items = _items(rows)
    work = [(f"{r['id']}#t{j}", items[r["id"]], (reps.get(r["id"]) or [None] * K)[j]) for r in rows for j in range(K)]
    done = check_many(work, data / "teacher_gen" / "tries.verdicts.jsonl", workers, fresh)
    recs = [done[k] for k, _, _ in work]
    _write(data / "teacher_gen" / "tries.scored.jsonl", recs)
    print(json.dumps({"tries": len(recs), "passed": sum(d["pass"] for d in recs),
                      "tasks_with_a_pass": len({d["key"].split("#")[0] for d in recs if d["pass"]})}, indent=1))


def select(data: Path, workers: int, fresh: bool) -> None:
    _need_image()
    rows, reps = tasks(data), _replies(data)
    verdicts = {d["key"]: d for d in E.load_rows(data / "teacher_gen" / "tries.scored.jsonl")}
    for r in rows:
        for j in range(K):
            d = verdicts.get(f"{r['id']}#t{j}")
            if d is None or d["h"] != _h((reps.get(r["id"]) or [None] * K)[j]):
                sys.exit(f"{r['id']}#t{j}: no verdict for the current reply; run `generate.py score` first")
    canon, hist = {}, [0] * (K + 1)
    for r in rows:
        j = next((j for j in range(K) if verdicts[f"{r['id']}#t{j}"]["pass"]), None)
        hist[K if j is None else j] += 1
        if j is None:
            continue
        frag, why = E.extract_reply(reps[r["id"]][j], r)
        if frag is None:
            raise SystemExit(f"{r['id']}#t{j} passed but the extractor now fails ({why})")
        canon[r["id"]] = [frag["helpers"], frag["code"]]
    print(f"kept try per task: t0 {hist[0]:,} / t1 {hist[1]:,} / t2 {hist[2]:,} / t3 {hist[3]:,} / none {hist[K]:,}")
    items = _items(rows)
    work = [(f"{i}#final", items[i], json.dumps(a, ensure_ascii=False)) for i, a in canon.items()]
    done = check_many(work, data / "teacher_gen" / "recheck.verdicts.jsonl", workers, fresh)
    _write(data / "teacher_gen" / "recheck.scored.jsonl", [done[k] for k, _, _ in work])
    failed = sum(not done[f"{i}#final"]["pass"] for i in canon)
    if canon and failed / len(canon) > RECHECK_MAX_FAIL:
        old = data / "teacher_answers.jsonl"
        if old.exists():                      # never leave an earlier file looking like this run's output
            old.rename(old.with_suffix(".jsonl.stale"))
            print(f"moved the earlier {old.name} to {old.name}.stale", flush=True)
        sys.exit(f"gate: {failed:,} of {len(canon):,} canonical answers fail the re-check "
                 f"(> {RECHECK_MAX_FAIL:.0%}); the checker is not stable; teacher_answers.jsonl not written")
    out, copies = [], 0
    for r in rows:
        i = r["id"]
        if i not in canon or not done[f"{i}#final"]["pass"]:
            continue
        if same_answer(canon[i], r["gold"]):
            copies += 1
            continue
        out.append({"task_id": i, "source": r["label"], "benchmark": r["source"], "licence": LICENCE[r["label"]],
                    "answer": json.dumps(canon[i], ensure_ascii=False)})
    p = data / "teacher_answers.jsonl"
    _write(p, out)
    print(json.dumps({"tasks": len(rows), "verified": len(canon), "recheck_failed": failed,
                      "same_as_gold": copies, "teacher_answers": len(out), "file": str(p)}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description="Teacher answers for distillation (inference run + Dafny filter).")
    ap.add_argument("--data", default=str(DATA), help="data folder written by data.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="PAID with --yes: inference run of the teacher, 4 tries per task")
    s.add_argument("--job", required=True, help="the teacher's fine-tuning job (train.py prints it)")
    s.add_argument("--max-hours", type=float, default=20.0,
                   help="the run stops itself after this (the reference generation took about 12.6 hours)")
    s.add_argument("--yes", action="store_true", help="PAID: start the inference run after the price quote")
    for n in ("score", "select"):
        c = sub.add_parser(n, help="free, needs Docker")
        c.add_argument("--workers", type=int, default=E.default_workers())
        c.add_argument("--fresh", action="store_true", help="drop saved verdicts and check everything again")
    a = ap.parse_args()
    data = Path(a.data)
    if a.cmd == "sample":
        from nextron_cloud import NexTron
        sample(NexTron(), a.job, data, yes=a.yes, max_hours=a.max_hours)
    elif a.cmd == "score":
        score(data, a.workers, a.fresh)
    else:
        select(data, a.workers, a.fresh)


if __name__ == "__main__":
    main()
