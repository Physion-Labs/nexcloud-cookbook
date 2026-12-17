"""Serve a model on NexCloud, ask every NMR structure-elucidation test item, score the replies; always stop the run.

  run      PAID with --yes: start an inference run of --job (a fine-tuned model) or --base (the untrained
           qwen3.8-27b, served directly), send every item of --eval-file not yet in --out (25 prompts per call),
           stop the run (also on Ctrl-C or an error), score. Without --yes it prints the run's price. Re-running the
           same command asks only the missing items.
  score    Free: exact match, exact match without stereochemistry, validity, no-answer rate, formula match, valid but
           wrong, mean Tanimoto similarity; for all items and for the items with and without a 13C spectrum.
  compare  Free: paired difference A - B in exact match (all items, with 13C, 1H only, and all items without
           stereochemistry), with a 95% CI (paired bootstrap over items, 10,000 draws, seed 15) and an exact McNemar p.

How an item is sent: the row's user message exactly as stored, no system prompt; greedy (temperature 0), one reply,
max_tokens 512.

Scoring: answer = the stripped text between the first "<SMILES>" and the next "</SMILES>"; none or empty is a miss.
An answer is valid if it has no "." (one molecule) and no internal whitespace and parses in RDKit. Exact match: its
canonical isomeric SMILES (written, re-parsed and written again) equals the row's "gold"; an invalid answer is a miss.

From the repository root, with R=recipes/nmr_structure_elucidation:
  python $R/evaluate.py run --job job_... --out $R/results/full_test.jsonl --yes
  python $R/evaluate.py run --base --max-hours 1.5 --out $R/results/base_test.jsonl --yes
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
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
MODEL = "qwen3.8-27b"
TAG_L, TAG_R = "<SMILES>", "</SMILES>"
MAX_TOKENS, CHUNK, SAMPLE_TIMEOUT = 512, 25, 300
SEED, DRAWS = 15, 10_000
EVAL_FILE = "recipes/nmr_structure_elucidation/data/test.jsonl"
_FP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


# ------------------------------------------------------------------ chemistry (also used by data.py) -------------
def _mol(s):
    if not s or any(c.isspace() for c in s.strip()):
        return None
    try:
        return Chem.MolFromSmiles(s.strip())
    except Exception:  # noqa: BLE001
        return None


@lru_cache(maxsize=200_000)
def canon(s, stereo=True):
    """Canonical SMILES (isomeric unless stereo=False), written, re-parsed and written again; None if unparsable."""
    m = _mol(s)
    if m is None:
        return None
    once = Chem.MolToSmiles(m, isomericSmiles=stereo, canonical=True)
    m2 = Chem.MolFromSmiles(once)
    return Chem.MolToSmiles(m2, isomericSmiles=stereo, canonical=True) if m2 is not None else None


def formula(s):
    m = _mol(s)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else None


def tanimoto(a, b):
    ma, mb = _mol(a), _mol(b)
    if ma is None or mb is None:
        return None
    return DataStructs.TanimotoSimilarity(_FP.GetFingerprint(ma), _FP.GetFingerprint(mb))


# ------------------------------------------------------------------ parsing and scoring --------------------------
def extract_answer(reply):
    text = reply or ""
    i = text.find(TAG_L)
    if i < 0:
        return None
    j = text.find(TAG_R, i + len(TAG_L))
    if j < 0:
        return None
    return text[i + len(TAG_L):j].strip() or None


def score_item(reply, gold, gold_formula):
    ans = extract_answer(reply)
    pred = canon(ans) if ans and "." not in ans else None
    em = pred is not None and pred == gold
    return {"answered": ans is not None, "valid": pred is not None, "em": bool(em),
            "em_nostereo": pred is not None and canon(pred, False) == canon(gold, False),
            "formula_match": pred is not None and formula(pred) == gold_formula,
            "tanimoto": (tanimoto(pred, gold) or 0.0) if pred is not None else 0.0,
            "valid_wrong": pred is not None and not em}


def summarise(items):
    n = len(items)
    pct = lambda k: round(100 * sum(bool(i[k]) for i in items) / n, 2)  # noqa: E731
    return {"n": n, "exact_match": pct("em"), "exact_match_nostereo": pct("em_nostereo"), "validity": pct("valid"),
            "no_answer_rate": round(100 - pct("answered"), 2), "formula_match": pct("formula_match"),
            "valid_but_wrong": pct("valid_wrong"), "tanimoto_mean": round(sum(i["tanimoto"] for i in items) / n, 4)}


SLICES = {"all": lambda r: True, "with_13c": lambda r: r["has_13c"], "only_1h": lambda r: not r["has_13c"]}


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
    items = [score_item(rep, r["gold"], r["formula"]) for r, rep in zip(rows, replies)]
    metrics = {name: summarise([it for r, it in zip(rows, items) if keep(r)]) for name, keep in SLICES.items()}
    return metrics, items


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
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = len(a)
    rng = np.random.default_rng(seed)
    diff = np.empty(draws)
    step = max(1, 2_000_000 // n)
    for s in range(0, draws, step):
        idx = rng.integers(0, n, size=(min(draws, s + step) - s, n))
        diff[s:s + len(idx)] = a[idx].mean(axis=1) * 100 - b[idx].mean(axis=1) * 100
    a_only, b_only = int(((a == 1) & (b == 0)).sum()), int(((b == 1) & (a == 0)).sum())
    return {"diff": round(float(100 * (a.mean() - b.mean())), 2),
            "ci95": [round(float(np.percentile(diff, 2.5)), 2), round(float(np.percentile(diff, 97.5)), 2)],
            "n": n, "a_only": a_only, "b_only": b_only, "mcnemar_p": mcnemar_exact(a_only, b_only)}


def compare(rows, items_a, items_b):
    out = {}
    for name, keep in SLICES.items():
        idx = [i for i, r in enumerate(rows) if keep(r)]
        out[name] = paired_bootstrap([items_a[i]["em"] for i in idx], [items_b[i]["em"] for i in idx])
    out["all_nostereo"] = paired_bootstrap([i["em_nostereo"] for i in items_a], [i["em_nostereo"] for i in items_b])
    return out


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
    run_id, name = None, f"nmr eval {eval_file.stem} {uuid.uuid4().hex[:8]}"
    try:
        kw = dict(max_hours=max_hours, idle_timeout=1800, name=name, tags=["nmr_structure_elucidation"])
        run_id = (client.inference.start(job_id=job_id, **kw) if job_id else client.inference.start(model=MODEL, **kw)).id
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
    ap = argparse.ArgumentParser(description="Ask the NMR structure-elucidation items through an inference run; score.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="PAID with --yes: serve a model and ask every item")
    who = r.add_mutually_exclusive_group(required=True)
    who.add_argument("--job", help="a fine-tuned job (train.py prints it)")
    who.add_argument("--base", action="store_true", help="the untrained qwen3.8-27b")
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
            print(json.dumps(score(rows, load_replies(a.out, rows))[0], indent=1))
    elif a.cmd == "score":
        for f in a.replies:
            print(json.dumps({"file": f, **score(rows, load_replies(f, rows))[0]}, indent=1))
    else:
        ma, ia = score(rows, load_replies(a.a, rows))
        mb, ib = score(rows, load_replies(a.b, rows))
        print(json.dumps({"a": a.a, "b": a.b, "exact_match_a": {k: v["exact_match"] for k, v in ma.items()},
                          "exact_match_b": {k: v["exact_match"] for k, v in mb.items()},
                          "a_minus_b": compare(rows, ia, ib)}, indent=1))


if __name__ == "__main__":
    main()
