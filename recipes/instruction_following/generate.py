"""Optional: make your own verified constraint replies for stages 2 and 3 instead of using the shipped ones.

The 3,892 generated rows in data_shipped/generated_rows.jsonl.gz were written by the reference stage-1 model and kept only when
Google's official IFEval checker passed them. This script repeats that with YOUR stage-1 model:

  1. ask each of the 3,635 prompts in data_shipped/generation_prompts.jsonl.gz (2,390 one-instruction prompts from
     allenai/RLVR-IFeval, 1,245 prompts with 2-5 instructions from UniLu/IF_multi_constraints_upto5_SFT) for --k replies,
     temperature 0.6, top_p 0.95, at most 4,096 tokens, on a NexCloud inference run of your stage-1 job;
  2. keep the replies that pass every instruction under the checker's strict rule, at most 2 different ones per prompt;
  3. write data/stage2_train_own.jsonl (your rows + the same 3,892 stage-1 replay rows, shuffled with seed 42) and
     data/stage3_train_own.jsonl (stage 3 with its 450 generated rows replaced by yours for the same prompts; a
     prompt with no reply of yours that passed is left out).

  python recipes/instruction_following/generate.py --job job_...          # price only (free)
  python recipes/instruction_following/generate.py --job job_... --yes    # PAID: sample, check, write the files
  python recipes/instruction_following/train.py --stage 2 --from-job job_... --yes \
      --train-file recipes/instruction_following/data/stage2_train_own.jsonl
  python recipes/instruction_following/train.py --stage 3 --from-job <your stage-2 job> --yes \
      --train-file recipes/instruction_following/data/stage3_train_own.jsonl

Sampling is random, so your rows (and their number) will differ from the shipped ones, and so may the results. The reference run also
picked, among passing replies, those with the largest margin on "at least N" counts and balanced instruction types;
this script keeps the first two different passing replies; it also samples every prompt --k times, where the reference
run sampled 16 times for the instruction types the stage-1 model was furthest behind on. The replay rows stay at
3,892, so if you get more or fewer verified rows than 3,892 the 1:1 mix of stage 2 changes. Needs, before anything is paid: data.py (stages 1
and 3: stage1_train.jsonl and stage3_train.jsonl) and evaluate.py prepare (the IFEval checker); both are checked first.
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import signal
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import benchmarks as B  # noqa: E402
from evaluate import EVAL, _interrupt, sample, saved, stop_run  # noqa: E402

DATA = HERE / "data"
SHIPPED = HERE / "data_shipped"
CHUNK = 50


def shipped(name: str) -> list[dict]:
    with gzip.open(SHIPPED / name, "rt", encoding="utf-8", newline="\n") as f:
        return [json.loads(x) for x in f.read().split("\n") if x]


def line(messages: list[dict]) -> str:
    return json.dumps({"messages": messages}, ensure_ascii=False) + "\n"


def sample_all(a, pool: list[dict], out: Path) -> None:
    done = saved(out)
    if [d["key"] for d in done] != [p["key"] for p in pool[:len(done)]]:
        raise SystemExit(f"{out} holds replies to other prompts")
    todo = pool[len(done):]
    print(f"{len(pool):,} prompts, {len(done):,} already sampled", flush=True)
    if not todo:
        return
    from nextron_cloud import NexTron
    client = NexTron()
    quote = client.inference.estimate(job_id=a.job, max_hours=a.max_hours)
    if quote.credits is None or not quote.enough:
        raise SystemExit(f"{a.job} cannot be served now, or the balance is too low for the hold")
    print(f"inference run of {a.job}: holds ${quote.credits / 100:.2f} for at most {a.max_hours} h")
    if not a.yes:
        print("price only (free). Add --yes to start the run.")
        sys.exit(0)
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _interrupt)
    run_id, name = None, f"instruction following generate {uuid.uuid4().hex[:8]}"
    try:
        run_id = client.inference.start(job_id=a.job, max_hours=a.max_hours, idle_timeout=1800, name=name,
                                        tags=["instruction_following"]).id
        client.inference.wait(run_id, timeout=3600)
        out.parent.mkdir(parents=True, exist_ok=True)
        with client.inference.connect(run_id) as live, out.open("a", encoding="utf-8") as f:
            for start in range(0, len(todo), CHUNK):
                chunk = todo[start:start + CHUNK]
                asks = [[{"role": "user", "content": p["prompt"]}] for p in chunk]
                batch = sample(live, asks, 4096, n=a.k, temperature=0.6, top_p=0.95, timeout=7200)
                if len(batch) != len(chunk):
                    raise RuntimeError(f"got {len(batch)} reply groups for {len(chunk)} prompts")
                for p, group in zip(chunk, batch):
                    f.write(json.dumps({"key": p["key"], "replies": [g.text or "" for g in group],
                                        "finish_reasons": [g.finish_reason for g in group]},
                                       ensure_ascii=False) + "\n")
                f.flush()
                print(f"  {len(done) + start + len(chunk):,}/{len(pool):,} prompts sampled", flush=True)
    finally:
        stop_run(client, run_id, name, bill_dir=out.parent, bill_prefix=f"{out.stem}.billing")


def verified(pool: list[dict], sampled: list[dict]) -> dict[str, list[str]]:
    """prompt -> up to 2 different replies that end normally and pass every instruction (strict)."""
    lib = B._ifeval_checker(EVAL / "raw")
    by_key = {s["key"]: s for s in sampled}
    keep = {}
    for p in pool:
        s = by_key[p["key"]]
        example = lib.InputExample(key=0, instruction_id_list=p["instruction_id_list"], prompt=p["prompt"],
                                   kwargs=[{k: v for k, v in d.items() if v is not None} for d in p["kwargs"]])
        good = []
        for text, fin in zip(s["replies"], s["finish_reasons"]):
            if fin == "stop" and text.strip() and text not in good and all(
                    lib.test_instruction_following_strict(example, {p["prompt"]: text}).follow_instruction_list):
                good.append(text)
            if len(good) == 2:
                break
        if good:   # two pool entries share a prompt text: their replies are merged, still at most 2
            have = keep.setdefault(p["prompt"], [])
            have += [t for t in good if t not in have][:2 - len(have)]
    return keep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True, help="your stage-1 job id")
    ap.add_argument("--k", type=int, default=8, help="replies sampled per prompt (default 8)")
    ap.add_argument("--max-hours", type=float, default=3.0)
    ap.add_argument("--yes", action="store_true", help="PAID: start the inference run")
    a = ap.parse_args()
    for need in ("stage1_train.jsonl", "stage3_train.jsonl"):
        if not (DATA / need).exists():
            raise SystemExit(f"{DATA / need} is missing: run data.py first (stages 1 and 3)")
    B._ifeval_checker(EVAL / "raw")   # exits unless evaluate.py prepare ran and nltk is 3.8
    pool = shipped("generation_prompts.jsonl.gz")
    out = DATA / "generated_samples.jsonl"
    sample_all(a, pool, out)
    keep = verified(pool, saved(out))
    own = [[{"role": "user", "content": prompt}, {"role": "assistant", "content": text}]
           for prompt, texts in keep.items() for text in texts]
    print(f"{len(own):,} verified replies for {len(keep):,} of {len(pool):,} prompts (shipped: 3,892)")

    stage1 = (DATA / "stage1_train.jsonl").read_bytes().split(b"\n")
    replay = [line(json.loads(stage1[e["id"]])["messages"]) for e in shipped("stage2_rows.jsonl.gz")
              if e["source"] == "stage1"]
    rows = [line(m) for m in own] + replay
    random.Random(42).shuffle(rows)
    with (DATA / "stage2_train_own.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.write("".join(rows))

    shipped_rows = shipped("generated_rows.jsonl.gz")
    stage3 = (DATA / "stage3_train.jsonl").read_bytes().split(b"\n")
    rows3, used, dropped = [], {}, 0
    for e, raw_line in zip(shipped("stage3_rows.jsonl.gz"), stage3):
        if e["source"] != "generated":
            rows3.append(raw_line.decode("utf-8") + "\n")
            continue
        prompt = shipped_rows[e["id"]]["messages"][0]["content"]
        texts = keep.get(prompt, [])
        i = used.get(prompt, 0)
        if i < len(texts):
            rows3.append(line([{"role": "user", "content": prompt}, {"role": "assistant", "content": texts[i]}]))
            used[prompt] = i + 1
        else:
            dropped += 1
    with (DATA / "stage3_train_own.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.write("".join(rows3))
    print(f"wrote {DATA / 'stage2_train_own.jsonl'} ({len(rows):,} rows) and {DATA / 'stage3_train_own.jsonl'} "
          f"({len(rows3):,} rows; {dropped} of 450 generated rows had no reply of yours and were left out)")


if __name__ == "__main__":
    main()
