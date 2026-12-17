"""Build the reaction-prediction data from SMolInstruct (forward synthesis + retrosynthesis): training, validation,
dev and test JSONL files.

Free and local: no NexCloud call. The only network use is one download from Hugging Face at a pinned revision.

What it does
1. Downloads data.zip of osunlp/SMolInstruct @ b3e02800 (v1.3.0; 692 MB) and keeps it only if its sha256 matches.
   (--zip uses a copy you already have; the same check applies.) Reads the forward_synthesis and retrosynthesis files
   straight from the zip; nothing else in it is used or run.
2. Rebuilds SMolInstruct's instruction samples: for each sample, its template with the molecule inside
   "<SMILES> ... </SMILES>" (user turn: reactants or product; assistant turn: the answer).
3. Splits:
   test   the official test split, all 8,218 rows in their original order (forward 4,062 + retro 4,156). "golds" lists
          every output of a test row with the same task and canonical input.
   dev    the official validation split minus 1 row whose product is a test product (4,140 rows; for choosing settings).
   val    500 forward + 500 retro rows of dev (seeded): the validation-loss set of the training jobs.
   train  the official train split minus 45 rows with an unparsable SMILES and 534 forward rows whose product is a
          dev or test product: 1,912,965 rows (forward 971,232 + retro 941,733), shuffled (seed 20261121).
   train_100k  50,000 forward + 50,000 retro rows of train (the subset of the learning-rate sweep).
   Products are compared as RDKit-canonical SMILES, so the RDKit version is pinned.

Output (in --out):
  sft_train_full.jsonl, sft_val_1k.jsonl       upload these (train.py does)
  sft_train_100k.jsonl                          for the learning-rate sweep
  dev_eval.jsonl, test.jsonl                    evaluation files (prompt, task, gold, golds); never upload
  stats.json                                    counts, removed rows and the sha256 of every file
Disk: about 0.7 GB plus the 692 MB zip. Time: about 1 h on 4 cores (estimate).

Run from the repository root (--out defaults to recipes/reaction_prediction/data):
  python recipes/reaction_prediction/data.py
With the pinned packages every file is byte-identical to the one behind README.md; stats.json says whether it matches.

Licences: see README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import urllib.request
import zipfile
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import canon_set  # noqa: E402  (the scorer's canonical SMILES)

HF_REPO, REVISION = "osunlp/SMolInstruct", "b3e028007c6abc043f62ed0aef4824dc9e86bacc"
ZIP_SHA256 = "8598664507b0b7768ed34f70db194625e60fc67a14e6fa4fa415952d52c45150"
TASKS = ("forward_synthesis", "retrosynthesis")
SPLITS = ("train", "dev", "test")
SEED = 20261121
SUBSETS = {"full": None, "100k": 50_000}             # rows per task
EXPECTED_SHA256 = {                                   # the files behind README.md
    "sft_train_full.jsonl": "ebd265593d4a55d98c1dcd4da847fb27c944238df8d3370e1dbdfb26c3bc889b",
    "sft_train_100k.jsonl": "af6ed11501121ac524a39d2a5374278bc67dd18ab9d985f86214396e1339608b",
    "sft_val_1k.jsonl": "3c0e29405927f1ae9c5030fb3a3173f8a4191caf3f87f43c3e1b9ea5564f228f",
    "dev_eval.jsonl": "bf94e3334b7103b0dabd511ddc4c7de507cb1b94d10c52d47022e06929bc863b",
    "test.jsonl": "65358a51d2e0751d929084c1350085c4f36ca480b225195417c9e011cba65e16",
}


def check(ok: bool, message) -> None:
    """A safety check that stays on under `python -O` (unlike assert)."""
    if not ok:
        raise RuntimeError(str(message))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def get_zip(out: Path, given: Path | None) -> Path:
    path = given or out / "raw" / "data.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{REVISION}/data.zip"
        print(f"downloading {url} (692 MB) ...", flush=True)
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"}),
                                    timeout=300) as r, open(part, "wb") as f:
            while c := r.read(1 << 22):
                f.write(c)
        part.replace(path)
    check(sha256_file(path) == ZIP_SHA256, f"{path}: sha256 differs from the pinned revision")
    return path


def load_split(zf: zipfile.ZipFile, split: str, task: str) -> list[dict]:
    """SMolInstruct's instruction samples for one split and task (its own sample list, templates and core tags)."""
    read = lambda name: zf.read(name).decode("utf-8")
    rec = json.loads(read(f"sample/instruction_tuning/{split}/{task}.json"))
    check(rec["task"] == task and rec["split"] == split and rec["template_name"] == "instruction_tuning", (split, task))
    templates = json.loads(read(f"template/instruction_tuning/{task}.json"))
    tags = json.loads(read(f"core_tag/{task}.json"))
    check(tags == {"input": ["<SMILES>", "</SMILES>"], "output": ["<SMILES>", "</SMILES>"]}, tags)
    data = [json.loads(x) for x in read(f"raw/{split}/{task}.jsonl").split("\n") if x.strip()]
    check(len(rec["samples"]) == len(data), (split, task, len(rec["samples"]), len(data)))
    rows = []
    for s in rec["samples"]:
        d = data[s["idx"]]
        check(d["task"] == task and d["split"] == split and isinstance(d["output"], str), s)
        t = templates[s["template_id"]]
        check(t["input"].count("<INPUT>") == 1 and t["output"].count("<OUTPUT>") == 1, t)
        rows.append({"id": f"{task}.{split}.{s['idx']}", "task": task,
                     "raw_input": d["input"], "raw_output": d["output"],
                     "user": t["input"].replace("<INPUT>", f"<SMILES> {d['input']} </SMILES>"),
                     "assistant": t["output"].replace("<OUTPUT>", f"<SMILES> {d['output']} </SMILES>")})
    check(len({r["id"] for r in rows}) == len(rows), f"{split}/{task}: duplicate ids")
    return rows


def _key(s: str) -> str | None:
    c = canon_set(s)
    return None if c is None else ".".join(c)


def add_keys(rows: list[dict], workers: int) -> None:
    """Canonical input, output and product (forward: output; retro: input) of every row."""
    with Pool(workers) as pool:
        keys = pool.map(_key, [r["raw_input"] for r in rows] + [r["raw_output"] for r in rows], chunksize=2000)
    n = len(rows)
    for r, ki, ko in zip(rows, keys[:n], keys[n:]):
        r["in_key"], r["out_key"] = ki, ko
        r["product_key"] = ko if r["task"] == "forward_synthesis" else ki


def write_jsonl(path: Path, rows) -> str:
    h = hashlib.sha256()
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False) + "\n"
            f.write(line)
            h.update(line.encode())
    tmp.replace(path)
    return h.hexdigest()


def chat(r: dict) -> dict:
    check(r["user"].strip() and r["assistant"].strip(), r["id"])
    return {"messages": [{"role": "user", "content": r["user"]}, {"role": "assistant", "content": r["assistant"]}]}


def eval_rows(rows: list[dict]) -> list[dict]:
    """Prompt-only rows with every accepted answer (outputs of rows with the same task and canonical input)."""
    key = lambda r: (r["task"], r["in_key"] or r["id"])
    golds: dict[tuple, list[str]] = {}
    for r in rows:
        g = golds.setdefault(key(r), [])
        if r["raw_output"] not in g:
            g.append(r["raw_output"])
    return [{"id": r["id"], "task": r["task"], "gold": r["raw_output"], "golds": golds[key(r)],
             "messages": [{"role": "user", "content": r["user"]}]} for r in rows]


def build(out: Path, zpath: Path, workers: int) -> dict:
    with zipfile.ZipFile(zpath) as zf:
        data = {(sp, t): load_split(zf, sp, t) for sp in SPLITS for t in TASKS}
    for (sp, t), rows in data.items():
        print(f"{sp}/{t}: {len(rows):,} rows; canonicalising ...", flush=True)
        add_keys(rows, workers)
    stats: dict = {"source": f"{HF_REPO}@{REVISION}", "removed": {}, "counts": {}, "sha256": {}}

    test = data[("test", TASKS[0])] + data[("test", TASKS[1])]
    test_products = {r["product_key"] for r in test if r["product_key"]}
    dev_all = data[("dev", TASKS[0])] + data[("dev", TASKS[1])]
    dev = [r for r in dev_all if r["in_key"] and r["out_key"] and r["product_key"] not in test_products]
    stats["removed"]["dev_product_in_test_or_unparsable"] = len(dev_all) - len(dev)
    held_products = test_products | {r["product_key"] for r in dev}

    pools = {}
    for t in TASKS:
        src = data[("train", t)]
        ok = [r for r in src if r["in_key"] and r["out_key"]]
        kept = [r for r in ok if r["product_key"] not in held_products]
        stats["removed"][f"train_{t}_unparsable"] = len(src) - len(ok)
        stats["removed"][f"train_{t}_product_in_dev_or_test"] = len(ok) - len(kept)
        kept.sort(key=lambda r: int(r["id"].rsplit(".", 1)[1]))
        random.Random(f"{SEED}-{t}").shuffle(kept)
        pools[t] = kept

    for name, per in SUBSETS.items():
        rows = [r for t in TASKS for r in (pools[t] if per is None else pools[t][:per])]
        random.Random(f"{SEED}-{name}").shuffle(rows)
        fname = f"sft_train_{name}.jsonl"
        stats["counts"][fname] = len(rows)
        stats["sha256"][fname] = write_jsonl(out / fname, (chat(r) for r in rows))

    rng = random.Random(f"{SEED}-val")
    val = [r for t in TASKS for r in rng.sample([d for d in dev if d["task"] == t], 500)]
    rng.shuffle(val)
    for fname, rows in (("sft_val_1k.jsonl", [chat(r) for r in val]), ("dev_eval.jsonl", eval_rows(dev)),
                        ("test.jsonl", eval_rows(test))):
        stats["counts"][fname] = len(rows)
        stats["sha256"][fname] = write_jsonl(out / fname, rows)
    stats["matches_reported_files"] = {k: stats["sha256"][k] == v for k, v in EXPECTED_SHA256.items()}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="recipes/reaction_prediction/data", help="output folder")
    ap.add_argument("--zip", type=Path, help="an existing copy of SMolInstruct's data.zip (checked by sha256)")
    ap.add_argument("--workers", type=int, default=4, help="processes for canonicalising SMILES")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stats = build(out, get_zip(out, a.zip), a.workers)
    print(json.dumps(stats, indent=1))
    same = all(stats["matches_reported_files"].values())
    print("all files " + ("match" if same else "DO NOT ALL MATCH") + " the files behind the reported results (sha256)")


if __name__ == "__main__":
    main()
