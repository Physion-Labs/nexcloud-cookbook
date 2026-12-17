"""Serve a model on NexCloud, ask every reaction-prediction test item, score the replies; always stop the run.

  run      PAID with --yes: start an inference run of --job (a fine-tuned model) or --base (the untrained
           qwen3.8-27b, served directly), send every item of --eval-file not yet in --out (250 prompts per call),
           stop the run (also on Ctrl-C or an error), score. Without --yes it prints the run's price. Re-running the
           same command asks only the missing items.
  score    Free: exact match per task and overall, LlaSMol's InChI exact match, validity and no-answer rate.
  compare  Free: paired difference A - B overall and per task, with a 95% CI (paired bootstrap over items, 10,000
           draws, seed 20261121), an exact McNemar p and, per task, Holm-adjusted p.

How an item is sent: the row's user message exactly as stored, no system prompt; greedy (temperature 0), one reply,
max_tokens 512.

Scoring: answer = the stripped text between the first "<SMILES>" and the next "</SMILES>"; none or empty is a miss.
Answer and gold are compared as sorted sets of RDKit-canonical fragments (split on ".", atom maps cleared, isomeric,
written twice); an unparsable fragment makes the answer invalid (a miss). Correct if equal to any entry of the row's
"golds" (every output of a test row with the same task and canonical input).

From the repository root, with R=recipes/reaction_prediction:
  python $R/evaluate.py run --job job_... --out $R/results/full_test.jsonl --yes
  python $R/evaluate.py run --base --out $R/results/base_test.jsonl --yes
  python $R/evaluate.py score $R/results/full_test.jsonl
  python $R/evaluate.py compare $R/results/full_test.jsonl $R/results/lora_test.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import time
import uuid
from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
MODEL = "qwen3.8-27b"
TAG_L, TAG_R = "<SMILES>", "</SMILES>"
MAX_TOKENS, CHUNK, SAMPLE_TIMEOUT = 512, 250, 300
SEED, DRAWS = 20261121, 10_000
EVAL_FILE = "recipes/reaction_prediction/data/test.jsonl"


# ------------------------------------------------------------------ parsing and scoring --------------------------
def extract_answer(reply):
    text = reply or ""
    i = text.find(TAG_L)
    if i < 0:
        return None
    j = text.find(TAG_R, i + len(TAG_L))
    if j < 0:
        return None
    ans = text[i + len(TAG_L):j].strip()
    return ans or None


def _canon_fragment(frag):
    mol = Chem.MolFromSmiles(frag)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
    smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    mol2 = Chem.MolFromSmiles(smi)
    if mol2 is None:
        return None
    return Chem.MolToSmiles(mol2, isomericSmiles=True, canonical=True)


def canon_set(smiles):
    """Sorted canonical fragments, or None (empty, internal whitespace, or any fragment unparsable)."""
    if not smiles or not smiles.strip() or any(c.isspace() for c in smiles.strip()):
        return None
    out = set()
    for frag in smiles.strip().split("."):
        if not frag:
            return None
        c = _canon_fragment(frag)
        if c is None or c == "":
            return None
        out.add(c)
    return tuple(sorted(out))


def inchi_set(smiles):
    if not smiles or not smiles.strip():
        return None
    out = set()
    for frag in smiles.strip().split("."):
        mol = Chem.MolFromSmiles(frag) if frag else None
        if mol is None:
            return None
        inchi = Chem.MolToInchi(mol)
        if not inchi:
            return None
        out.add(inchi)
    return tuple(sorted(out))


def score_item(reply, golds):
    ans = extract_answer(reply)
    pred = canon_set(ans)
    em = pred is not None and any(pred == canon_set(g) for g in golds)
    pred_i = inchi_set(ans) if pred is not None else None
    lem = pred_i is not None and any(pred_i == inchi_set(g) for g in golds)
    return {"answered": ans is not None, "valid": pred is not None, "em": bool(em), "llasmol_em": bool(lem)}


def summarise(items):
    n = len(items)
    answered = sum(i["answered"] for i in items)
    valid = sum(i["valid"] for i in items)
    return {"n": n,
            "exact_match": round(100 * sum(i["em"] for i in items) / n, 2),
            "llasmol_exact_match": round(100 * sum(i["llasmol_em"] for i in items) / n, 2),
            "validity_all": round(100 * valid / n, 2),
            "validity_of_answered": round(100 * valid / answered, 2) if answered else None,
            "no_answer_rate": round(100 * (n - answered) / n, 2)}


def load_rows(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def load_replies(path, rows):
    """Replies in file order of the test rows; a missing reply is None (a miss). Unknown or duplicate ids fail."""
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
        print(f"note: {path}: {missing} test rows have no reply (scored as unanswered)", file=sys.stderr)
    return [out.get(r["id"]) for r in rows]


def score(rows, replies):
    items = [score_item(rep, r["golds"]) for r, rep in zip(rows, replies)]
    metrics = {}
    for task in sorted({r["task"] for r in rows}) + ["all"]:
        idx = [i for i, r in enumerate(rows) if task == "all" or r["task"] == task]
        metrics[task] = summarise([items[i] for i in idx])
    return metrics, [it["em"] for it in items]


# ------------------------------------------------------------------ paired comparison ------------------------------
def mcnemar_exact(b, c):
    m = b + c
    if m == 0:
        return 1.0
    k = min(b, c)
    logs = [math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) - m * math.log(2) for i in range(k + 1)]
    top = max(logs)
    return min(1.0, 2 * math.exp(top) * sum(math.exp(x - top) for x in logs))


def paired_bootstrap(a, b, draws=DRAWS, seed=SEED):
    import numpy as np
    n = len(a)
    d = np.array([int(x) - int(y) for x, y in zip(a, b)], dtype=np.int64)
    rng = np.random.default_rng(seed)
    stats = np.empty(draws)
    for s in range(0, draws, 500):
        idx = rng.integers(0, n, size=(min(500, draws - s), n))
        stats[s:s + len(idx)] = 100 * d[idx].sum(axis=1) / n
    stats.sort()
    lo, hi = float(stats[int(0.025 * draws)]), float(stats[int(0.975 * draws) - 1])
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    return {"diff": round(100 * int(d.sum()) / n, 2), "ci95": [round(lo, 2), round(hi, 2)], "n": n,
            "a_only": a_only, "b_only": b_only, "mcnemar_p": mcnemar_exact(a_only, b_only)}


def compare(rows, em_a, em_b):
    tasks = [r["task"] for r in rows]
    per, ps = {}, {}
    for t in sorted(set(tasks)):
        idx = [i for i, x in enumerate(tasks) if x == t]
        per[t] = paired_bootstrap([em_a[i] for i in idx], [em_b[i] for i in idx])
        ps[t] = per[t]["mcnemar_p"]
    run = 0.0
    for i, t in enumerate(sorted(ps, key=ps.get)):          # Holm step-down over the two tasks
        run = max(run, min(1.0, (len(ps) - i) * ps[t]))
        per[t]["holm_p"] = run
    return {"all": paired_bootstrap(em_a, em_b), **per}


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


def evaluate(client, job_id, eval_file: Path, out: Path, *, yes=False, max_hours=1.0, model=MODEL) -> None:
    rows = load_rows(eval_file)
    done = saved(out)
    if [d["id"] for d in done] != [r["id"] for r in rows[:len(done)]]:
        raise SystemExit(f"{out} holds replies to other items; use another --out")
    print(f"{len(rows):,} items, {len(done):,} already answered", flush=True)
    if len(done) >= len(rows):
        return
    quote = (client.inference.estimate(job_id=job_id, max_hours=max_hours) if job_id
             else client.inference.estimate(model=model, max_hours=max_hours))
    print(f"inference run of {job_id or model}: holds ${(quote.credits or 0) / 100:.2f} for at most {max_hours} h; "
          f"token prices (cents per million) {quote.token_prices}")
    if not yes:
        print("price only (free). Add --yes to start the run.")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _interrupt)
    run_id, name = None, f"reaction eval {eval_file.stem} {uuid.uuid4().hex[:8]}"
    try:
        kw = dict(max_hours=max_hours, idle_timeout=1800, name=name, tags=["reaction_prediction"])
        run = client.inference.start(job_id=job_id, **kw) if job_id else client.inference.start(model=model, **kw)
        run_id = run.id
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
                print(f"  {len(done):,}/{len(rows):,} answered", flush=True)
    except BaseException:
        print("interrupted or failed; replies so far are saved. Run the same command again to resume.", flush=True)
        raise
    finally:
        stop_run(client, run_id, name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the reaction-prediction items through an inference run; score.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="PAID with --yes: serve a model and ask every item")
    who = r.add_mutually_exclusive_group(required=True)
    who.add_argument("--job", help="a fine-tuned job (train.py prints it)")
    who.add_argument("--base", action="store_true", help="the untrained model (--model)")
    r.add_argument("--model", default=MODEL, help="the model --base serves (default qwen3.8-27b)")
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
        evaluate(NexTron(), a.job, Path(a.eval_file), Path(a.out), yes=a.yes, max_hours=a.max_hours,
                 model=a.model)
        if a.yes:
            print(json.dumps(score(rows, load_replies(a.out, rows))[0], indent=1))
    elif a.cmd == "score":
        for f in a.replies:
            print(json.dumps({"file": f, **score(rows, load_replies(f, rows))[0]}, indent=1))
    else:
        ma, ema = score(rows, load_replies(a.a, rows))
        mb, emb = score(rows, load_replies(a.b, rows))
        print(json.dumps({"a": a.a, "b": a.b, "exact_match_a": {k: v["exact_match"] for k, v in ma.items()},
                          "exact_match_b": {k: v["exact_match"] for k, v in mb.items()},
                          "a_minus_b": compare(rows, ema, emb)}, indent=1))


if __name__ == "__main__":
    main()
