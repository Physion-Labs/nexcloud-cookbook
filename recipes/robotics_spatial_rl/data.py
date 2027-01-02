"""Build this recipe's RL training pool and dev set, byte for byte, from two public datasets plus the shipped row lists.

    python recipes/robotics_spatial_rl/data.py --out recipes/robotics_spatial_rl/data

Pinned library versions (the JPEG bytes of the XVR images depend on Pillow's bundled libjpeg):

    uv run --no-project --python 3.12 --with pillow==13.0.0 --with pyarrow==26.0.1 \\
        python recipes/robotics_spatial_rl/data.py --out recipes/robotics_spatial_rl/data

Downloads, at pinned revisions and checked by sha256, into <out>/raw/ (restartable: partial files are kept as .part):

    array/SAT @ bda5dde9      SAT_train.parquet           4.56 GB  (MIT; synthetic ProcTHOR scenes)
    Jaehwisong/XVR @ 0639821  train.jsonl                 0.14 GB  (per-source licences: WildRGB-D MIT, RoboSet MIT,
                              image_shards/images_NNN.tar 82.8 GB   DROID CC BY 4.0, FMB CC BY 4.0)
                              (all 38 training shards 000-037: the images used are spread over all of them)

then writes:

    pool.jsonl     20,000 questions  the RL training pool: SAT 10,281 + XVR 9,719
    dev.jsonl       2,552 questions  the dev set, watched during training only (SAT 1,850 incl. both option orders of the
                                     2-option items, XVR 702)
    images/sat/    SAT images, bytes exactly as stored in the parquet, named <sha1 of the bytes>.<jpg|png>
    images/xvr/    XVR images: each shard image (PNG or JPEG) decoded and saved as JPEG quality 85, no resizing, <name>.jpg
                   (51,062 images in all, 8,396 SAT + 42,666 XVR, 1.81 GB: the images of pool.jsonl plus dev.jsonl)

pool.jsonl keeps the order of the larger pool it was drawn from (rows sorted by id, as strings); the trainer reads it
in that order. dev.jsonl is sorted by id the same way.

Row format (one JSON object per line):
    {"messages": [{"role": "system", "content": "You are a helpful assistant."},
                  {"role": "user", "content": [{"type": "image", "image": "images/..."}, ..., {"type": "text", "text": ...}]}],
     "_meta": {"id", "bench", "answer", "allowed", "type", "src", "pool"[, "task", "task_name"]}}
  SAT: the images, then the question, the options shuffled per item (random.Random("20261220:sat:<row>"), because SAT
       lists the correct option first) as "A. ...", "B. ...", and "Answer with the letter of the correct option only."
       answer = the gold letter. id = "sat:<1-based row in SAT_train.parquet>" ("...:swap" = same item, options reversed).
  XVR: the official prompt blocks unchanged, images and text interleaved; answer = ground_truth_answer, lower case.
       id = "xvr:<sample_id>". type = the XVR task.
  "answer" and "allowed" are what the reward function checks: a reply is right when its final answer equals "answer".

How the 20,000 questions were chosen (done once; the row lists below are the result, so you do not need to redo it):
  SAT train rows that share an image with SAT val, or repeat a SAT val question and options, were dropped; so were SAT
  rows whose options are bare letters, and XVR AgiBot rows. The rest was split by scene group (items that share an image
  or a source episode stay together) into dev, an RL pool of 45,297 and a supervised pool; 20,000 RL-pool questions were
  then drawn at random (random.Random(2).sample).

What ships in data_shipped/ (all gzip):
    pool_ids.txt.gz          the 20,000 pool ids, in pool.jsonl order
    dev_ids.txt.gz           the 2,552 dev ids, in dev.jsonl order
    image_sha256.tsv.gz      "<path>\\t<sha256>" for every image; each image is checked and a wrong one is deleted
    filter_counts.jsonl.gz   the base model's pass counts on the 20,000 questions: {"id", "type", "right", "n", "cut"}
                             = right replies out of n = 8 sampled replies (temperature 1), and how many replies hit the
                             length limit. Questions at 8/8 (4,532), and at 0/8 with no reply cut short (1,719), teach
                             nothing and are left out of training (6,251 in all; 13,749 remain). With this file you can
                             skip the filter pass (paid: train.py --filter redoes it with the base model).

Every output is checked against the sha256 of the reference file; a file that differs is deleted and the script
stops. Sizes: about 88 GB (downloads) + 1.81 GB (images) + 0.05 GB (jsonl). Time: the
downloads, then about 12 minutes (hashing the downloads, reading the parquet, re-encoding the XVR images).
"""
import argparse
import ast
import gzip
import hashlib
import io
import json
import random
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
SHIPPED = HERE / "data_shipped"
HF = "https://huggingface.co/datasets"
SAT = ("array/SAT", "bda5dde942d7f7b41bff7935f086ed9a9e348ae3")
XVR = ("Jaehwisong/XVR", "0639821632060975f7b21082a8101c2a0f1a2be9")
# (local path under raw/, (repo, revision), path in repo, sha256)
SOURCES = [
    ("sat/SAT_train.parquet", SAT, "SAT_train.parquet", "7103623171c5270a633d7ba9bc646b61bb4401e3efe3b9d1dc441762e082821a"),
    ("xvr/train.jsonl", XVR, "train.jsonl", "c39c04a1d9152f3f6ca10fd4058509a46e2548a05352f15f901843b720ed4ec8"),
]
SHARDS = {  # XVR image shard number -> sha256 (training shards 000-037; each holds images the recipe uses)
    0: "eabbe72041c03ef9e1099fea49424e3930b63e3b02e420b67f7f3a6bad4a77b7",
    1: "b920869c55406dfc807b8f35c983758736d3b9230a33b2d1880bd180803ed092",
    2: "7f71d620b74d5c1af2ca18a402f563d6ce5a936c94691656976890895f65675a",
    3: "5d3db05b2897d2f0997e1d5ed069f40223dee775d5153257ad54f2887ef879f2",
    4: "c2e59c59848fe5fc1b666a74cd150d1ccb234cea36b0dbf11cb1fdb85e36beeb",
    5: "e74179102579cb57f090830ae5ffb7157b9f51191a39e3204ef80314beea94af",
    6: "dd79c3d259b141352f5d9144dd55e57c7700c1a771e535b864fe522a29308480",
    7: "5f4be0846720723ab4e92f64d04529a807a21a9667504a8706f217250360e347",
    8: "71c069910e5f4e7ecd32478d0c0e15f45b0800feb3bb8e0cf0ed858f8e85585a",
    9: "7e8de693e1e0459d6b82d43a43453cf8e4ff2128dfb02c58b32b046a3fe4d469",
    10: "5cba0ff04dbab40dbdef675d32a2cee53b7190f82f660a6bee6aa61556a51888",
    11: "35eaf718e33f8f5c014b3138c4f1a7ca977ddef54269c3f5701a15a180ebf344",
    12: "0069803bd3eba0ec324be0de1b598d0b1f9e726e4fc77c32ee1a7ffe278da9d5",
    13: "28313d71235ee9ba348d11e2a4f4f9cc2de36899f83b85fdbb9b13dd71883da7",
    14: "cbb623922c24fa2dde32b7cce688f9ab549cbed3ae5af5cf0630aaedb2895f93",
    15: "669663ef884db9a0bb768a5f43acdc510d8f9e16fda8093ecc14a03521bde919",
    16: "332435e04e9753406e9f3c5e83221e71bb82355923b09fdd7bea4c1a32c90717",
    17: "ed43de6b0438e2b1dbaa3e89fc937541c372f3c8c20058de41a4ae866e359a89",
    18: "3ce383bdce972bd73229b201bcbc242b2eb6e549ca6d451f81da0210e87f0cb8",
    19: "14e6ea8fc47b50c69093892f407edc378536d354e59606536961246d7506d48e",
    20: "6eb20b304cb80ec9470a8032470eb8a8e0b27554909f812bb973ecf771243f11",
    21: "b15fdfd28c7a5d6d00dc4388c4576602a9f15c33be3c43581b6267913ced9070",
    22: "75ce88c764babd56674db06a6fa21c72e2601fbe1ea3db2812eb61c05325a473",
    23: "034851546e5db06e18c95c20fa79edfef694e944ee5bf9fa0d473418e175e37d",
    24: "3f766069eb469f0bcf46696641fa8c5a54ca31209d05f1f7d822b710c17f7b18",
    25: "7577bc11f8569f9a16e6e1f866d2b0a2e7297142843fee4b499deb960905b771",
    26: "54ed9e512fb260bea00268d743ec8caf1139109f536ff26d4b8bf1a88152bb0c",
    27: "8a05b918808245cd5f5841878dcd966906218d2e313547170ebd471354c87b95",
    28: "dd37bfe3077aa4321e400912cda69d8c885900601902b885f8920f09b5710c20",
    29: "c920a3d0ab1e67199df738f0e76d79b2f4b7fafe0b56d9f93d3c6d5ecc5e4d79",
    30: "e52b8435a1b36463d2db8db77989123aa351593bf1c59bc36adf029784eeeb70",
    31: "5efd469cc3a64b37a0a46a205d906a21029f0b8e33b5a41acfb5fd85fa0690e0",
    32: "b96cb353a8de7718068b68187e70ae4351b57fd13ee5ef929993346a263ac2de",
    33: "8bfb64ed228bbcdb704ef9a7087fa49fefbe8b9e8eb3b1364fe9b98f5b0bff43",
    34: "646fb790d3924a805d717caa6c1fe1b40406aeeac7dc65faca208934c736b56e",
    35: "6f45df74908617eca27eff6c1770da3d25a65d9211676ad9268c8f4ba91d6a30",
    36: "6280be64f46fc7c4dd9354bc321613bdd23b02d392c12bda1c0c029e232aeead",
    37: "4aae4005b83ac8ebfc8ef5f3b96f94a613f445e93d50a878a6ded0d41d746c07",
}
EXPECTED = {
    "pool.jsonl": "f6df542e3688914c6325a24109de5443ab8eda53e5b92e20bbf68a8f592968ed",
    "dev.jsonl": "7bcd6c0f40939a42860bde2c7dd067a6d9a5d86b010e20316f5c718cff18bca2",
}
SYSTEM = "You are a helpful assistant."
SAT_SUFFIX = "\nAnswer with the letter of the correct option only."
SAT_TEST_TYPES = ["action_consequence", "action_sequence", "goal_aim", "obj_movement", "perspective"]
XVR_TASKS = {"task1": ("temporal_verification", list("123456")), "task2": ("cross_scenario_localization", list("456")),
             "task3": ("directional_view_localization", list("123456")),
             "task4": ("language_conditioned_localization", list("123456")),
             "task6": ("spatial_verification", list("123456")),
             "task9": ("point_correspondence", ["blue", "green", "purple", "red", "yellow"]),
             "task10": ("directional_correspondence", ["blue", "green", "red", "yellow"]),
             "task11": ("viewpoint_localization", list("123456"))}
SEED = 20261220
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, sha: str, tries: int = 5) -> None:
    """Download url to dest (resuming a .part file), then check its sha256."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        part = dest.with_name(dest.name + ".part")
        for attempt in range(1, tries + 1):
            try:
                have = part.stat().st_size if part.exists() else 0
                req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
                print(f"downloading {url}" + (f" (resuming at {have:,} B)" if have else ""), flush=True)
                with urllib.request.urlopen(req, timeout=120) as r, part.open("ab" if have and r.status == 206 else "wb") as f:
                    while block := r.read(1 << 22):
                        f.write(block)
                part.rename(dest)
                break
            except OSError as e:
                if attempt == tries:
                    sys.exit(f"download failed after {tries} tries: {url}: {e}")
                print(f"  try {attempt} failed ({e}); retrying in {30 * attempt} s", flush=True)
                time.sleep(30 * attempt)
    got = sha256(dest)
    if got != sha:
        sys.exit(f"{dest}: sha256 {got} does not match the pinned file ({sha}); delete it and rerun")


def download(raw: Path) -> None:
    for name, (repo, rev), rpath, sha in SOURCES:
        fetch(f"{HF}/{repo}/resolve/{rev}/{rpath}", raw / name, sha)
    for n, sha in sorted(SHARDS.items()):
        fetch(f"{HF}/{XVR[0]}/resolve/{XVR[1]}/image_shards/images_{n:03d}.tar",
              raw / f"xvr/image_shards/images_{n:03d}.tar", sha)


def shipped(name: str) -> list[str]:
    with gzip.open(SHIPPED / name, "rt", encoding="utf-8", newline="\n") as f:
        return f.read().split("\n")[:-1]


def sat_items(raw: Path, need: set[int]) -> tuple[dict, dict]:
    """SAT rows by 1-based row number -> (content, answer, letters, question type, row); images path -> bytes."""
    items, images = {}, {}
    cols = ["image_bytes", "question", "answers", "question_type", "correct_answer"]
    k = 0
    for b in pq.ParquetFile(raw / "sat/SAT_train.parquet").iter_batches(batch_size=2000, columns=cols):
        for imgs, q, ans, qt, ca in zip(*[b.column(c).to_pylist() for c in cols]):
            k += 1
            if k not in need:
                continue
            opts = [str(x) for x in (ast.literal_eval(ans) if isinstance(ans, str) else list(ans))]
            paths = []
            for x in imgs:
                ext = ".png" if x[:8] == PNG_MAGIC else ".jpg"
                p = f"images/sat/{hashlib.sha1(x).hexdigest()}{ext}"
                images[p] = x
                paths.append(p)
            o = opts[:]
            random.Random(f"{SEED}:sat:{k}").shuffle(o)
            items[k] = {"q": q, "opts": o, "correct": str(ca), "paths": paths,
                        "type": qt if qt in SAT_TEST_TYPES else "other"}
    return items, images


def sat_row(it: dict, k: int, swap: bool, pool: str) -> dict:
    o = it["opts"][::-1] if swap else it["opts"]
    letters = "ABCDE"[:len(o)]
    text = it["q"] + "\n" + "\n".join(f"{c}. {v}" for c, v in zip(letters, o)) + SAT_SUFFIX
    content = [{"type": "image", "image": p} for p in it["paths"]] + [{"type": "text", "text": text}]
    meta = {"id": f"sat:{k}" + (":swap" if swap else ""), "bench": "sat", "answer": letters[o.index(it["correct"])],
            "allowed": list("ABCDE"[:len(it["opts"])]), "type": it["type"], "src": f"SAT_train row {k}", "pool": pool}
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}], "_meta": meta}


def xvr_row(r: dict, pool: str) -> dict:
    name, allowed = XVR_TASKS[r["task"]]
    content = [{"type": "image", "image": f"images/xvr/{Path(bl['image_url']['url']).stem}.jpg"} if bl["type"] == "image_url"
               else {"type": "text", "text": bl["text"]} for bl in r["prompt_blocks"]]
    meta = {"id": "xvr:" + r["sample_id"], "bench": "xvr", "answer": str(r["ground_truth_answer"]).strip().lower(),
            "allowed": allowed, "type": r["task"], "src": f"XVR train {r['sample_id']}", "pool": pool,
            "task": r["task"], "task_name": name}
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}], "_meta": meta}


def write(out: Path, name: str, rows: list[dict]) -> None:
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    ok = hashlib.sha256(data).hexdigest() == EXPECTED[name]
    if ok:
        part = out / (name + ".part")
        part.write_bytes(data)
        part.replace(out / name)
    print(f"{name}: {len(rows):,} rows {'match' if ok else 'DIFFER from'} the reference file", flush=True)
    if not ok:
        (out / name).unlink(missing_ok=True)
        sys.exit("stopping: a training file differs; check the downloads and the shipped files")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "data",
                    help="keep the default: train.py and evaluate.py read data/ next to them")
    out = ap.parse_args().out.resolve()
    raw = out / "raw"
    t0 = time.time()
    download(raw)
    pool_ids, dev_ids = shipped("pool_ids.txt.gz"), shipped("dev_ids.txt.gz")
    image_sha = dict(x.split("\t") for x in shipped("image_sha256.tsv.gz"))
    ids = [("rl_pool", i) for i in pool_ids] + [("dev", i) for i in dev_ids]

    sat_need = {int(i.split(":")[1]) for _, i in ids if i.startswith("sat:")}
    xvr_need = {i[4:] for _, i in ids if i.startswith("xvr:")}
    print(f"reading SAT rows ({len(sat_need):,} needed)", flush=True)
    sat, images = sat_items(raw, sat_need)
    xvr = {}
    with (raw / "xvr/train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["sample_id"] in xvr_need:
                xvr[r["sample_id"]] = r
    missing = (sat_need - sat.keys()) | (xvr_need - xvr.keys())
    if missing:
        sys.exit(f"{len(missing)} rows not found in the downloads, e.g. {next(iter(missing))}")

    def row(pool: str, i: str) -> dict:
        if i.startswith("xvr:"):
            return xvr_row(xvr[i[4:]], pool)
        k = int(i.split(":")[1])
        return sat_row(sat[k], k, i.endswith(":swap"), pool)

    rows = {"pool.jsonl": [row(p, i) for p, i in ids if p == "rl_pool"],
            "dev.jsonl": [row(p, i) for p, i in ids if p == "dev"]}
    out.mkdir(parents=True, exist_ok=True)
    for name, rs in rows.items():
        write(out, name, rs)

    # images: SAT bytes as stored; XVR images re-encoded as JPEG q85. Each is checked against its sha256.
    used = {c["image"] for rs in rows.values() for r in rs for c in r["messages"][1]["content"] if c["type"] == "image"}
    if used != image_sha.keys():
        sys.exit("the rows reference a different image set than image_sha256.tsv.gz")
    bad = 0
    (out / "images/sat").mkdir(parents=True, exist_ok=True)
    (out / "images/xvr").mkdir(parents=True, exist_ok=True)

    def save(path: str, data: bytes) -> None:
        nonlocal bad
        dest = out / path
        if hashlib.sha256(data).hexdigest() == image_sha[path]:
            dest.write_bytes(data)
        else:
            bad += 1
            dest.unlink(missing_ok=True)

    for p in sorted(used):
        if p.startswith("images/sat/"):
            save(p, images[p])
    todo = {Path(p).stem: p for p in used if p.startswith("images/xvr/")}
    print(f"re-encoding {len(todo):,} XVR images", flush=True)
    for n in sorted(SHARDS):
        with tarfile.open(raw / f"xvr/image_shards/images_{n:03d}.tar") as tf:
            for m in tf:
                stem = Path(m.name.split("/")[-1]).stem
                if m.isfile() and stem in todo:
                    buf = io.BytesIO()
                    Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB").save(buf, "JPEG", quality=85)
                    save(todo.pop(stem), buf.getvalue())
    if todo:
        sys.exit(f"{len(todo)} XVR images not found in the shards, e.g. {next(iter(todo))}")
    print(f"images: {len(used) - bad:,} of {len(used):,} match the reference images", flush=True)
    if bad:
        sys.exit(f"stopping: {bad} images differ (deleted); use the pinned Pillow version (see the top of this file)")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
