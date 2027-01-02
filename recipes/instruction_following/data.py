"""Build the three training files of this recipe, byte for byte, from public datasets plus the shipped rows.

    python recipes/instruction_following/data.py --out recipes/instruction_following/data

Downloads five Hugging Face datasets at pinned revisions (about 8.6 GB, checked by sha256, kept in <out>/raw/), then
writes:

    stage1_train.jsonl   285,585 conversations  broad chat: Nemotron instruction-following chat + Aya (via Tulu 3)
    stage1_val.jsonl       1,996 conversations  held out from the same pool, for validation loss in stages 1 and 2
    stage2_train.jsonl     7,784 conversations  3,892 verified constraint replies + 3,892 stage-1 replay
    stage3_train.jsonl    13,580 conversations  10,000 new published verified examples + 3,580 carried over

and, with --stage ablations, the training files of the two ablations in the README:

    ablation_single_only_train.jsonl   4,406  stage 2 without multi-instruction rows: 2,203 generated + 2,203 replay
    ablation_small_stage3_train.jsonl  2,648  a smaller stage 3: 1,852 UniLu + 450 generated + 346 stage-1 rows

Every line is {"messages": [{"role": ..., "content": ...}, ...]}. Each file is checked against the sha256 of the reference file;
the script stops if one differs.

What ships in data_shipped/ (all gzip):
    stage1_{train,val}_rows.tsv.gz  the stage-1 rows in training order: "<source>\t<row id>"
    stage2_rows.jsonl.gz            stage-2 rows in order: {"source": "stage1"|"generated", "id": n}
    stage3_rows.jsonl.gz            stage-3 rows in order: {"source": "argilla"|"kimify"|"unilu"|"stage1"|"generated", "id": ...}
    ablation_*_rows.jsonl.gz        the two ablation files' rows, same format
    generated_rows.jsonl.gz         the 3,892 replies the reference stage-1 model wrote and the IFEval checker passed
                                    (generate.py makes your own instead)
Row ids: Nemotron = "<file>:<uuid>", Aya = the Tulu "id", Argilla = "key", Kimify = "row_id", UniLu = "key",
stage1 = 0-based line in stage1_train.jsonl, generated = 0-based line in generated_rows.jsonl.

Download 8.6 GB, output 4.1 GB. Time: the download, then about 5 minutes.
"""
import argparse
import gzip
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SHIPPED = HERE / "data_shipped"
HF = "https://huggingface.co/datasets"

# (local name, repo, revision, path in repo, sha256)
SOURCES = [
    ("nemotron/chat_if.jsonl", "nvidia/Nemotron-Instruction-Following-Chat-v1", "83dcd3aded0d289b0bbc018d3f9af4c5dd4005df",
     "data/chat_if.jsonl", "37f9ecc3c41dc5e97cfd6fca962a94afbc8713349900ea6f413c040df549ddb8"),
    ("nemotron/structured_outputs.jsonl", "nvidia/Nemotron-Instruction-Following-Chat-v1", "83dcd3aded0d289b0bbc018d3f9af4c5dd4005df",
     "data/structured_outputs.jsonl", "03e4cc9a657f9f193860d82fe49764acc6b298f6ce6811497412aa5a0181ec77"),
] + [
    (f"tulu/train-0000{i}-of-00006.parquet", "allenai/tulu-3-sft-mixture", "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be",
     f"data/train-0000{i}-of-00006.parquet", sha) for i, sha in enumerate([
         "41d4524345443ccca4202df2f01d84d84371afcde36f637178e0e2bcd14f79c7", "c612164eabfacb99e37de582bf91712f878602755cf87daaa514bdeebec71f56", "e15d19cb441578dacefa251e18023e2612497eaead1191c8b31acebf1a45260b", "b9e312d1a0e777a3a64450cb89d2e28116ef96b4f85875157deddc811599be79", "44ddad0bc45d272c4be32bd78a1473c0902e153d42178366414e0532ab29dd27", "244ec7ec0591fc67553ca0c9f42a0cba2b34a100438369bd323267a93b3b34ca"])
] + [
    ("argilla/filtered.parquet", "argilla/ifeval-like-data", "56505d1771e36fa5aa07aa9a1b39008fe60a8487",
     "filtered/train-00000-of-00001.parquet", "6787f8d3945a409adfdeccc5be868a47c88fa458d641f89f5d1b1abf202d414e"),
    ("kimify/kimify-ifeval-like.jsonl", "ramendik/kimify-ifeval-like", "09cb76723bb871d7e21603fe5c78667fa7fbcb9a",
     "kimify-ifeval-like.jsonl", "69e7fe3e3c0e5ec7b57adfca8a12d7bd1f7ae03809108b746f5869e99408574e"),
    ("unilu/IF_multi_constraints_upto5_SFT.parquet", "UniLu/IF_multi_constraints_upto5_SFT", "c5af3227e618b5c980806ad992a03da457b48234",
     "IF_multi_constraints_upto5_SFT.parquet", "a817894a2ab55c0e22c2ea67ce3f747092fa7fa24d3ec248f73145866b190371"),
]
AYA_SOURCE = "ai2-adapt-dev/tulu_v3.9_aya_100k"

EXPECTED = {
    "stage1_train.jsonl": "964f78bb3a680b2347984cc9fdd6dad93a75f5c54e24d27696c7ebc92a2fd3db",
    "stage1_val.jsonl": "ce5b317aa292af9ab390d43bec3a0549e6d75d2caff33eb5ae2612b9da13c58f",
    "stage2_train.jsonl": "32133af620a6386f8d45ec6c86029c0c0f29850b7a0f4e0a2d9339f856252401",
    "stage3_train.jsonl": "bc5ff97908d69f58e22e626707164007238c4148be94259db78f5afe680da8c6",
    "ablation_single_only_train.jsonl": "603821b9b3a0032899068f99a4c6084ea35e8c7e99775c40ea379904af83eb14",
    "ablation_small_stage3_train.jsonl": "7f002f886512237e6badf632901333957cea0bee905d47a97f7f0c2a22351f50",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


NEEDS = {"1": ("nemotron/", "tulu/"), "2": (), "3": ("argilla/", "kimify/", "unilu/"),
         "all": ("nemotron/", "tulu/", "argilla/", "kimify/", "unilu/"), "ablations": ("argilla/", "kimify/", "unilu/")}


def download(raw: Path, stage: str) -> None:
    for name, repo, rev, rpath, sha in SOURCES:
        if not name.startswith(NEEDS[stage]):
            continue
        dest = raw / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            print(f"downloading {repo}/{rpath}", flush=True)
            part = dest.with_suffix(dest.suffix + ".part")
            with urllib.request.urlopen(f"{HF}/{repo}/resolve/{rev}/{rpath}", timeout=120) as r, part.open("wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
            part.rename(dest)
        got = sha256(dest)
        if not got.startswith(sha):
            sys.exit(f"{dest}: sha256 {got} does not match the pinned file ({sha}...); delete it and rerun")


def line(messages: list[dict]) -> str:
    return json.dumps({"messages": messages}, ensure_ascii=False) + "\n"


def clean(messages) -> list[dict]:
    """Keep role and content only; drop empty system messages (as when the pool was built)."""
    out = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str):
            raise ValueError(f"unexpected message {role!r}")
        if role == "system" and not content.strip():
            continue
        out.append({"role": role, "content": content})
    return out


def read_lines(path: Path) -> list[bytes]:
    """JSONL lines split on \\n only (str.splitlines() also splits on U+2028 inside the text)."""
    data = path.read_bytes()
    return data.split(b"\n")[:-1] if data.endswith(b"\n") else data.split(b"\n")


def shipped(name: str) -> list[str]:
    with gzip.open(SHIPPED / name, "rt", encoding="utf-8", newline="\n") as f:
        return f.read().split("\n")[:-1]


def write(out: Path, name: str, lines) -> None:
    h, n = hashlib.sha256(), 0
    part = out / (name + ".part")
    with part.open("w", encoding="utf-8", newline="\n") as f:
        for text in lines:
            f.write(text)
            h.update(text.encode("utf-8"))
            n += 1
    ok = h.hexdigest() == EXPECTED[name]
    if ok:
        part.replace(out / name)
    else:
        part.unlink()
    print(f"wrote {out / name} ({n:,} rows) {'matches' if ok else 'DIFFERS from'} the reference file", flush=True)
    if not ok:
        sys.exit("stopping: a training file differs; check the downloads and the shipped files")


def stage1(raw: Path, out: Path) -> None:
    splits = {s: [tuple(x.split("\t")) for x in shipped(f"stage1_{s}_rows.tsv.gz")] for s in ("train", "val")}
    need = {key for rows in splits.values() for key in rows}
    where: dict = {}
    for stem in ("chat_if", "structured_outputs"):
        path = raw / "nemotron" / f"{stem}.jsonl"
        with path.open("rb") as f:
            offset = 0
            for i, raw_line in enumerate(f):
                uuid = json.loads(raw_line).get("uuid", i)
                key = (f"nemotron_{stem}", f"{stem}:{uuid}")
                if key in need and key not in where:
                    where[key] = (path, offset)
                offset += len(raw_line)
    for shard in sorted((raw / "tulu").glob("train-*.parquet")):
        table = pq.read_table(shard, columns=["id", "messages", "source"]).to_pylist()
        for row in table:
            key = ("tulu_aya", row["id"])
            if row["source"] == AYA_SOURCE and key in need and key not in where:
                where[key] = line(clean(row["messages"]))
    missing = need - where.keys()
    if missing:
        sys.exit(f"{len(missing)} stage-1 rows not found in the downloads, e.g. {next(iter(missing))}")
    handles: dict = {}

    def rows(keys):
        for key in keys:
            v = where[key]
            if isinstance(v, str):
                yield v
            else:
                f = handles.setdefault(v[0], v[0].open("rb"))
                f.seek(v[1])
                yield line(clean(json.loads(f.readline())["messages"]))

    write(out, "stage1_train.jsonl", rows(splits["train"]))
    write(out, "stage1_val.jsonl", rows(splits["val"]))
    for f in handles.values():
        f.close()


def stage2(out: Path) -> None:
    pool = read_lines(out / "stage1_train.jsonl")
    generated = [json.loads(x)["messages"] for x in shipped("generated_rows.jsonl.gz")]
    entries = [json.loads(x) for x in shipped("stage2_rows.jsonl.gz")]
    write(out, "stage2_train.jsonl", (line(json.loads(pool[e["id"]])["messages"]) if e["source"] == "stage1"
                                      else line(generated[e["id"]]) for e in entries))


def from_manifest(raw: Path, out: Path, manifest: str, name: str) -> None:
    def pair(prompt, response):
        return [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]

    src = {
        "argilla": {str(r["key"]): pair(r["prompt"], r["response"]) for r in
                    pq.read_table(raw / "argilla/filtered.parquet", columns=["key", "prompt", "response"]).to_pylist()},
        "kimify": {str(json.loads(x)["row_id"]): json.loads(x)["messages"] for x in
                   read_lines(raw / "kimify/kimify-ifeval-like.jsonl")},
        "unilu": {str(r["key"]): pair(r["prompt"], r["response"]) for r in
                  pq.read_table(raw / "unilu/IF_multi_constraints_upto5_SFT.parquet",
                                columns=["key", "prompt", "response"]).to_pylist()},
    }
    pool = read_lines(out / "stage1_train.jsonl")
    generated = [json.loads(x)["messages"] for x in shipped("generated_rows.jsonl.gz")]

    def rows():
        for e in map(json.loads, shipped(manifest)):
            if e["source"] == "stage1":
                yield line(json.loads(pool[e["id"]])["messages"])
            elif e["source"] == "generated":
                yield line(generated[e["id"]])
            else:
                yield line(src[e["source"]][str(e["id"])])

    write(out, name, rows())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "data")
    ap.add_argument("--stage", choices=["1", "2", "3", "all", "ablations"], default="all",
                    help="2, 3 and ablations need stage1_train.jsonl from stage 1; all = 1, 2 and 3")
    a = ap.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    download(out / "raw", a.stage)
    if a.stage in ("1", "all"):
        stage1(out / "raw", out)
    if a.stage in ("2", "all"):
        stage2(out)
    if a.stage in ("3", "all"):
        from_manifest(out / "raw", out, "stage3_rows.jsonl.gz", "stage3_train.jsonl")
    if a.stage == "ablations":
        for n in ("ablation_single_only", "ablation_small_stage3"):
            from_manifest(out / "raw", out, f"{n}_rows.jsonl.gz", f"{n}_train.jsonl")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
