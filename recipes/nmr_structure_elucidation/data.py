"""Build the NMR structure-elucidation data from NMRexp: training, validation, dev and test JSONL files.

Free and local: no NexCloud call. The only network use is one download from Hugging Face at a pinned revision.

What it does
1. Downloads NMRexp_10to24_1_0811_sc_less_than_1.parquet of Zenodo-ML/NMRexp-Experimental-NMR-Spectra-16809534
   @ 3a62c61a (317 MB) and keeps it only if its sha256 matches. (--parquet uses a copy you already have; the same check
   applies.) Only six columns are read: filename, smiles, nmr_type, nmr_frequency, nmr_solvent, nmr_shift.
2. One example per 1H record: the molecular formula, the 1H peak list and, when the same paper has a 13C record of the
   same molecule, the first such 13C peak list; the answer is the RDKit-canonical SMILES in <SMILES> ... </SMILES>.
   Dropped: molecules with more than one fragment or an unparsable SMILES, 1H peak lists longer than 1,500 characters,
   exact duplicate (prompt, answer) pairs, and the 200 molecules of excluded_molecules.txt (in no split).
3. Splits, disjoint by molecule and by Bemis-Murcko scaffold: molecules are grouped by scaffold; groups of at most 50
   molecules with a ring scaffold are taken in a fixed hashed order, whole groups, until test has 5,000 molecules and
   then dev 2,000 (the 10 left-over molecules of the last groups are in no split). One example per test/dev molecule.
   Training gets all remaining examples outside test/dev scaffolds, minus 3 whose 1H peak list equals a
   test/dev one; seeded shuffle.
   So the test set has only scaffolds never seen in training, no acyclic molecules and no very common scaffolds.

Output (in --out):
  sft_train_full.jsonl (1,373,609), sft_val_1k.jsonl (first 1,000 dev)   upload these (train.py does)
  sft_train_100k.jsonl (first 100,000 train rows)                          for the learning-rate sweep
  dev_eval.jsonl (2,000), test.jsonl (5,000)                               evaluation files; never upload
  stats.json                                                               counts and the sha256 of every file
Disk: about 1.0 GB plus the 317 MB download. Time: about 10 min on 4 cores; about 8 GB of memory (estimate).

Run from the repository root (--out defaults to recipes/nmr_structure_elucidation/data):
  python recipes/nmr_structure_elucidation/data.py
With the pinned packages every file is byte-identical to the one behind README.md; stats.json says whether it matches.

Licences: see README.md.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
import urllib.request
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import TAG_L, TAG_R, _mol, canon, formula  # noqa: E402  (the scorer's canonical SMILES)

HF_REPO, REVISION = "Zenodo-ML/NMRexp-Experimental-NMR-Spectra-16809534", "3a62c61a599bc8b553189402deef36fcaed15f04"
FILE = "NMRexp_10to24_1_0811_sc_less_than_1.parquet"
FILE_SHA256 = "88d4bfa5bc24620f59aa8f24186df1f6d8306e58bfbdf33d5e74782e510d30bf"
SALT, SEED = "nmr_structure_elucidation_v1", 42
N_TEST, N_DEV, N_VAL, N_100K = 5_000, 2_000, 1_000, 100_000
GROUP_MAX, MAX_SHIFT_CHARS = 50, 1_500
TASK = ("Task: Determine the structure of the compound. Give its SMILES string between <SMILES> and </SMILES>, "
        "with no other text.")
EXPECTED_SHA256 = {                                   # the files behind README.md
    "sft_train_full.jsonl": "e285180d944f43f9d1ba410a557f2d883895d40b16eda94a6f7c1deccee39cce",
    "sft_train_100k.jsonl": "53501ee0fdc61f1e3e05d364a61d7d5a332dbd3212c9ceb0b1a38cc8d11114b4",
    "sft_val_1k.jsonl": "8de2ad1873225a747e70a2d32f5ee8f1a13051a59f5b7ac11e84b6d1761e8eac",
    "dev_eval.jsonl": "42af03bdbf3063b1546a0c3ef6a1a11e0a39d7b9813e091a0a659246fdd20ede",
    "test.jsonl": "0e8c131370b05dc8c9228f63fcdef5174828aea6c68b458d11ea7f5770fefc98",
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


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def get_parquet(out: Path, given: Path | None) -> Path:
    path = given or out / "raw" / FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{REVISION}/{FILE}"
        print(f"downloading {url} (317 MB) ...", flush=True)
        part = path.with_name(path.name + ".part")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"}),
                                    timeout=300) as r, open(part, "wb") as f:
            while c := r.read(1 << 22):
                f.write(c)
        part.replace(path)
    check(sha256_file(path) == FILE_SHA256, f"{path}: sha256 differs from the pinned revision")
    return path


def scaffold(s):
    """Bemis-Murcko scaffold (no stereo), canonical SMILES; '' for an acyclic molecule; None if it fails."""
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    m = _mol(s)
    if m is None:
        return None
    try:
        sc = MurckoScaffold.GetScaffoldForMol(m)
        return Chem.MolToSmiles(sc, isomericSmiles=False, canonical=True) if sc is not None else ""
    except Exception:  # noqa: BLE001
        return None


def process(raw: str) -> tuple:
    """One dataset SMILES -> (canonical, canonical without stereo, formula, fragments, scaffold)."""
    c = canon(raw)
    if c is None:
        return (None, None, None, 0, None)
    return (c, canon(c, False), formula(c), c.count(".") + 1, scaffold(c) if "." not in c else None)


def _val(v) -> str:
    return "" if v in (None, "None", "nan", "") else str(v).strip()


def head(freq, solvent) -> str:
    return ", ".join(p for p in (_val(freq), _val(solvent)) if p)


def make_prompt(formula_: str, h_type: str, h_head: str, h_shift: str, c13: tuple | None) -> str:
    lines = [f"Experimental NMR data of one organic compound (molecular formula {formula_}).",
             f"{h_type} ({h_head}): δ {h_shift}"]
    if c13:
        lines.append(f"{c13[0]} ({c13[1]}): δ {c13[2]}")
    return "\n".join(lines) + "\n\n" + TASK


def assign_splits(groups: dict) -> dict:
    """Whole scaffold groups (ring scaffold, <= GROUP_MAX molecules) in hashed order: test first, then dev."""
    eligible = sorted((s for s, m in groups.items() if s != "" and len(m) <= GROUP_MAX), key=lambda s: h(SALT + "|" + s))
    out = {"test_scaffolds": set(), "dev_scaffolds": set()}
    it = iter(eligible)
    for name, n in (("test", N_TEST), ("dev", N_DEV)):
        pool = []
        while len(pool) < n:
            s = next(it, None)
            check(s is not None, f"not enough scaffold groups for {name}")
            out[f"{name}_scaffolds"].add(s)
            pool += sorted(groups[s])
        pool.sort(key=lambda m: h(SALT + "|mol|" + m))
        out[name], out[f"{name}_leftover"] = pool[:n], pool[n:]
    out["discarded"] = out.pop("test_leftover") + out.pop("dev_leftover")
    return out


def write_jsonl(path: Path, rows) -> str:
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return sha256_file(path)


def build(out: Path, parquet: Path, workers: int) -> dict:
    import pyarrow.parquet as pq
    cols = ["filename", "smiles", "nmr_type", "nmr_frequency", "nmr_solvent", "nmr_shift"]
    t = pq.read_table(parquet, columns=cols)
    col, n_rows = {c: t[c].to_pylist() for c in cols}, t.num_rows
    counts: dict = {"parquet_rows": n_rows}
    is1h = [str(x or "").startswith("1H") for x in col["nmr_type"]]
    is13c = [str(x or "").startswith("13C") for x in col["nmr_type"]]
    counts["rows_1h"], counts["rows_13c"] = sum(is1h), sum(is13c)

    c13 = {}                                                     # first 13C record per (paper, molecule)
    for i in range(n_rows):
        if is13c[i]:
            s = (col["nmr_shift"][i] or "").strip()
            k = (col["filename"][i], col["smiles"][i])
            if s and len(s) <= MAX_SHIFT_CHARS and k not in c13:
                c13[k] = (col["nmr_type"][i], head(col["nmr_frequency"][i], col["nmr_solvent"][i]), s)

    raw_smiles = sorted({col["smiles"][i] for i in range(n_rows) if is1h[i]})
    print(f"{n_rows:,} records; canonicalising {len(raw_smiles):,} molecules ...", flush=True)
    with Pool(workers) as pool:
        proc = dict(zip(raw_smiles, pool.map(process, raw_smiles, chunksize=2000)))

    drop = collections.Counter()
    pairs, seen = [], set()
    for i in range(n_rows):
        if not is1h[i]:
            continue
        can, can_ns, form, nfrag, scaf = proc[col["smiles"][i]]
        shift = (col["nmr_shift"][i] or "").strip()
        why = ("unparsable_smiles" if can is None or form is None else "multi_fragment" if nfrag > 1 else
               "scaffold_failed" if scaf is None else "empty_1h" if not shift else
               "1h_too_long" if len(shift) > MAX_SHIFT_CHARS else None)
        if why:
            drop[why] += 1
            continue
        c = c13.get((col["filename"][i], col["smiles"][i]))
        prompt = make_prompt(form, col["nmr_type"][i], head(col["nmr_frequency"][i], col["nmr_solvent"][i]), shift, c)
        key = h(prompt + "\t" + can)
        if key in seen:
            drop["duplicate_pair"] += 1
            continue
        seen.add(key)
        pairs.append({"key": key, "prompt": prompt, "canon": can, "canon_ns": can_ns, "formula": form,
                      "scaffold": scaf, "shift_1h": shift, "has_13c": c is not None, "filename": col["filename"][i],
                      "row": i})
    counts["dropped"] = dict(drop)
    counts["examples_after_dedupe"] = len(pairs)

    excluded = {canon(x.strip(), False) for x in open(HERE / "excluded_molecules.txt", encoding="utf-8") if x.strip()}
    check(len(excluded) == 200 and None not in excluded, "excluded_molecules.txt: expected 200 parsable molecules")
    n0 = len(pairs)
    pairs = [p for p in pairs if p["canon_ns"] not in excluded]
    counts["dropped"]["excluded_molecules"] = n0 - len(pairs)
    groups = collections.defaultdict(set)
    for p in pairs:
        groups[p["scaffold"]].add(p["canon"])
    counts["molecules"], counts["scaffold_groups"] = sum(len(g) for g in groups.values()), len(groups)
    sp = assign_splits(groups)

    def pick(mols):
        want, best = set(mols), {}
        for p in pairs:
            if p["canon"] in want and (p["canon"] not in best or p["key"] < best[p["canon"]]["key"]):
                best[p["canon"]] = p
        return [best[m] for m in mols]

    test, dev = pick(sp["test"]), pick(sp["dev"])
    held_scaf = sp["test_scaffolds"] | sp["dev_scaffolds"]
    held_texts = {p["shift_1h"] for p in test + dev}
    tdrop = collections.Counter()
    train = []
    for p in pairs:
        if p["scaffold"] in held_scaf:
            tdrop["test_or_dev_scaffold"] += 1
        elif p["shift_1h"] in held_texts:
            tdrop["1h_equals_test_or_dev"] += 1
        else:
            train.append(p)
    random.Random(SEED).shuffle(train)
    counts["train_dropped"] = dict(tdrop)

    for name, s in (("test", test), ("dev", dev)):               # disjoint from train
        for k in ("canon", "canon_ns", "scaffold", "shift_1h"):
            check(not ({p[k] for p in s} & {p[k] for p in train}), f"{name} overlaps train on {k}")
    check(not ({p["scaffold"] for p in test} & {p["scaffold"] for p in dev}), "test and dev share a scaffold")
    check(len(test) == N_TEST and len(dev) == N_DEV and len(train) > N_100K, "split sizes")
    counts.update(test_scaffold_groups=len(sp["test_scaffolds"]), dev_scaffold_groups=len(sp["dev_scaffolds"]),
                  leftover_molecules_in_no_split=len(sp["discarded"]))

    sft = lambda p: {"messages": [{"role": "user", "content": p["prompt"]},                   # noqa: E731
                                  {"role": "assistant", "content": f"{TAG_L} {p['canon']} {TAG_R}"}]}
    ev = lambda p, split: {"id": f"nmr_{p['key'][:16]}", "split": split, "gold": p["canon"],  # noqa: E731
                           "formula": p["formula"], "scaffold": p["scaffold"], "has_13c": p["has_13c"],
                           "source_filename": p["filename"], "parquet_row": p["row"],
                           "messages": [{"role": "user", "content": p["prompt"]}]}
    files = {"sft_train_full.jsonl": (sft(p) for p in train), "sft_train_100k.jsonl": (sft(p) for p in train[:N_100K]),
             "sft_val_1k.jsonl": (sft(p) for p in dev[:N_VAL]), "dev_eval.jsonl": (ev(p, "dev") for p in dev),
             "test.jsonl": (ev(p, "test") for p in test)}
    sizes = {"sft_train_full.jsonl": len(train), "sft_train_100k.jsonl": N_100K, "sft_val_1k.jsonl": N_VAL,
             "dev_eval.jsonl": N_DEV, "test.jsonl": N_TEST}
    stats = {"source": f"{HF_REPO}@{REVISION}/{FILE}", "counts": counts, "rows": sizes,
             "sha256": {f: write_jsonl(out / f, rows) for f, rows in files.items()},
             "has_13c_share": {n: round(sum(p["has_13c"] for p in s) / len(s), 4)
                               for n, s in (("train", train), ("dev", dev), ("test", test))}}
    stats["matches_reported_files"] = {k: stats["sha256"][k] == v for k, v in EXPECTED_SHA256.items()}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="recipes/nmr_structure_elucidation/data", help="output folder")
    ap.add_argument("--parquet", type=Path, help=f"an existing copy of {FILE} (checked by sha256)")
    ap.add_argument("--workers", type=int, default=4, help="processes for canonicalising SMILES")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stats = build(out, get_parquet(out, a.parquet), a.workers)
    print(json.dumps(stats, indent=1))
    same = all(stats["matches_reported_files"].values())
    print("all files " + ("match" if same else "DO NOT ALL MATCH") + " the files behind the reported results (sha256)")


if __name__ == "__main__":
    main()
