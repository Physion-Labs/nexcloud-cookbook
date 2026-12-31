"""The ten spatial-reasoning benchmarks of this recipe: pinned sources, test files, prompts and scorers.

Used by evaluate.py (and by train.py for the reward: answer_of / correct). Every model gets the same messages: the
system message "You are a helpful assistant." and one user message with the item's images and text, rendered by
NexCloud with the served model's own chat template. Greedy decoding, thinking off, one reply of at most 1,024 tokens.

  sat_synthetic      SAT synthetic val (array/SAT, SAT_val.parquet): 4,001 two-option questions on AI2-THOR renders.
                     Circular: every question is asked twice (both option orders) and counts only if both are right.
  sat_real           SAT real-image test (SAT_test.parquet): 150 questions, circular like above (300 prompts).
  xvr                XVR eval (Jaehwisong/XVR, xvr_eval.jsonl): 1,866 multi-view robot questions, the official prompt
                     blocks unchanged. Scored with the authors' official answer parser (regex_answer_parser.py).
  refspatial         RefSpatial-Bench location + placement, held-out test part (134 items): point at the referred
                     spot; score = share of the reply's points inside the ground-truth mask (official metric).
  refspatial_unseen  RefSpatial-Bench unseen split, held-out test part (51 items), scored the same way.
  robospatial        RoboSpatial-Home configuration + compatibility, held-out test part (152 yes/no questions).
  mmsi               MMSI-Bench: 1,000 multi-image questions, options A-D.
  cvbench_2d         CV-Bench 2D (Relation 650 + Count 788 = 1,438). Headline = plain accuracy over the rows; the
                     official CV-Bench 2D score (mean of the ADE20K and COCO accuracies) is printed beside it.
  cvbench_3d         CV-Bench 3D (Depth 600 + Distance 600 = 1,200).
  spinbench          SpinBench test.jsonl (2,739 questions, the paper's test set).

Held-out test parts: RefSpatial-Bench and RoboSpatial-Home were split once, before any result was read, into a dev
third (used only to choose among training settings) and a test two-thirds (reported here). Rows are grouped by image
(no image in both parts) and the split is drawn per benchmark split with seed 20261221 (heldout_split below). The
resulting 337 test ids are also shipped in data_shipped/heldout_test_ids.json and checked against the rule.

Answer extraction for multiple choice / yes-no (the same lenient rule for every model): an empty <think></think> pair
is dropped; then <answer>X</answer>, else the last "answer is X" / "Answer: X", else the one allowed answer that occurs
(if only one distinct one does), else a reply that starts with an allowed answer, else the last allowed answer that
occurs. A reply cut at the token limit, a reply with thinking text, a missing reply or an error counts as wrong.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import importlib.util
import io
import json
import random
import re
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HF = "https://huggingface.co/datasets"
SYSTEM = "You are a helpful assistant."
MAX_TOKENS = 1024
SUFFIX = "Answer with the letter of the correct option only."
REV = {"refspatial": "5cb4c34a36c09962442fc5b76e2e462b75008329", "robospatial": "7ef1b43b20087ef284e0e9017ef51dd143814c59",
       "xvr": "0639821632060975f7b21082a8101c2a0f1a2be9", "sat": "bda5dde942d7f7b41bff7935f086ed9a9e348ae3",
       "cvbench": "bc284db50d036958861cb60cdd7b77612052ce0d", "mmsi": "ec7c92bfaf7728fcca1d61e3e224e190af309436",
       "spin": "291aaab6aa820f9975eff8a193914a240f5a60fe"}
REPO = {"refspatial": "BAAI/RefSpatial-Bench", "robospatial": "chanhee-luke/RoboSpatial-Home", "xvr": "Jaehwisong/XVR",
        "sat": "array/SAT", "cvbench": "nyu-visionx/CV-Bench", "mmsi": "RunsenXu/MMSI-Bench", "spin": "YuyouZhang/SpinBench"}
# The XVR authors' answer parser (cross-view-relations code repository, evaluation/regex_answer_parser.py). Its
# repository states no licence, so it is not shipped here: prepare downloads it, or copies it from --xvr-parser.
XVR_PARSER_URL = ("https://raw.githubusercontent.com/cross-view-relations/cross-view-relations/"
                  "326c662eb6c4d4a358a1f6ae4eaaebb2153476b8/evaluation/regex_answer_parser.py")   # no licence: fetched, not shipped
XVR_PARSER_SHA = "a45d327e36c31ed95cc3a3b9a4c69b32f282dc8feea033ae7c8da395217730b0"

# local file under raw/ -> (dataset key, path in the dataset repo, sha256)
FILES = {
    "refspatial/location.parquet": ("refspatial", "data/location-00000-of-00001.parquet",
                                    "8a8893a5e37db47b0e104d5c7613acdac48a0359d68e798f677ac195a9b0dd97"),
    "refspatial/placement.parquet": ("refspatial", "data/placement-00000-of-00001.parquet",
                                     "fcf6f1f6fa04c738f7c1c788fa9fa7d33a28713226be2f15a40f15ac1572f470"),
    "refspatial/unseen.parquet": ("refspatial", "data/unseen-00000-of-00001.parquet",
                                  "4efbcf513874800d7655761c04a1c42d229560de227753dea0c4b625a5f5462f"),
    "robospatial/configuration.parquet": ("robospatial", "data/configuration-00000-of-00001.parquet",
                                          "3285b623776a9423bcd77146ea15cc1c335d4a31d5398230cb1ce1f3a85ec0e6"),
    "robospatial/compatibility.parquet": ("robospatial", "data/compatibility-00000-of-00001.parquet",
                                          "a740caa089f91d49611173e98043160d33213afdeff964808a7a28fc1da71ca2"),
    "xvr/xvr_eval.jsonl": ("xvr", "xvr_eval.jsonl", "f0d73e680ea246ef7ddac82db0753f0a3386d42dca2cdcbf2ab667143f944d9f"),
    "xvr/images_038.tar": ("xvr", "image_shards/images_038.tar",
                           "9363867ac4d7f1e2b0e12720bd16bff4f32cc22159b97510c66eb853c0a761da"),
    "xvr/images_039.tar": ("xvr", "image_shards/images_039.tar",
                           "b22e73e236d37f6c8f8ee8a4cdc81a0134d27f57a9c11d44f49fc875980d4642"),
    "sat/SAT_val.parquet": ("sat", "SAT_val.parquet", "3e606d36368a54106cd02314660adadf40d2587a914ce565798141e0357483e1"),
    "sat/SAT_test.parquet": ("sat", "SAT_test.parquet", "eea844ab8c45da93254a676d0f79d2d4e5d310489fa55cf992aaa73e7f567be2"),
    "cvbench/test_2d.parquet": ("cvbench", "test_2d.parquet", "33196034ef4bf3265cae4a7ff5c4071b2ff1cc21123e8e285c6a91393897ecbc"),
    "cvbench/test_3d.parquet": ("cvbench", "test_3d.parquet", "ef91fe8b5392eb2a16e318ca68fa02449d45ba1e152afece12a0a526e9fbbc25"),
    "mmsi/MMSI_Bench.parquet": ("mmsi", "MMSI_Bench.parquet",
                                "72a9c94699ca88f3eba79f330ab28965ee537bccd7cbf563265982a6ff8b74b4"),
    "spin/test.jsonl": ("spin", "test.jsonl", "0315f4e5723a33ce24138055051c6b5ceb90ded66b37e850e258ded0553059d2"),
    "spin/test_small.jsonl": ("spin", "test_small.jsonl",
                              "e2b7c4f9ebe8be9b480ffea4ced54c7aa5321c00c2fe78c610c046640d2420aa"),
    "spin/images.zip": ("spin", "images.zip", "116a9883eb6fb4dd37a63684f3fbc0326e79f9b7f471e10cdc5fbc4da69f95a3"),
}
NEEDS = {"sat_synthetic": ["sat/SAT_val.parquet"], "sat_real": ["sat/SAT_test.parquet"],
         "xvr": ["xvr/xvr_eval.jsonl", "xvr/images_038.tar", "xvr/images_039.tar"],
         "refspatial": [f"refspatial/{s}.parquet" for s in ("location", "placement", "unseen")] +
                       [f"robospatial/{s}.parquet" for s in ("configuration", "compatibility")],
         "mmsi": ["mmsi/MMSI_Bench.parquet"], "cvbench_2d": ["cvbench/test_2d.parquet"],
         "cvbench_3d": ["cvbench/test_3d.parquet"], "spinbench": ["spin/test.jsonl", "spin/test_small.jsonl", "spin/images.zip"]}
NEEDS["refspatial_unseen"] = NEEDS["robospatial"] = NEEDS["refspatial"]
BENCHMARKS = ["sat_synthetic", "sat_real", "xvr", "refspatial", "refspatial_unseen", "robospatial", "mmsi",
              "cvbench_2d", "cvbench_3d", "spinbench"]
ALL = BENCHMARKS
# sha256 of the test files prepare writes (data/eval/<bench>.jsonl); equal to the files the reported numbers used
TEST_SHA256 = {
 "sat_synthetic": "19093edec4537e61e21fecbc639bf7217853abe50e3ec9d3d4751044c42f75c0",
 "sat_real": "0b3d8da3d18aa57c670417745eb1bd4ccb93f0de7edec35849494a2a143a30f2",
 "xvr": "72d60263a093dd93b4695a54c5279952b0509d88f77a289599c526426955b16f",
 "refspatial": "5b8687f6bd83480983bd2d16afde07b183760e471f2c81cc5ab3cc3bef75eeee",
 "refspatial_unseen": "d981850786c5825503047c2cdbdd8b9a15187d96efd78d221d2b8f2ecd1c2acc",
 "robospatial": "9333b4b63038440112a5794e7f0a9122e1ae42bffec85e3da415e6f20e3c1b9e",
 "mmsi": "a6c01d390a001f0b5303eff14b04a84756c5fda562a5c3573e3570451929569b",
 "cvbench_2d": "1336d645cb6a08ac6db4a0b1800de9e806a7a26ba6409be0c50605b0f9575de1",
 "cvbench_3d": "f5d374874283b53ab1cc22155ccdeebe784188db745d5522c875326a951808d8",
 "spinbench": "b981714731b043550d9d07af3f8ab11ca148cfff15df99fe86f851aa52cd07a0",
}
CIRCULAR = {"sat_synthetic", "sat_real"}
HELDOUT_SEED, HELDOUT_DEV_FRAC = 20261221, 1 / 3


def max_tokens(bench: str) -> int:
    return MAX_TOKENS


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _fetch(url: str, dest: Path, sha: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "recipe-downloader"})
    with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
        for b in iter(lambda: r.read(1 << 20), b""):
            f.write(b)
    if _sha_file(tmp) != sha:
        tmp.unlink()
        raise SystemExit(f"{url}: sha256 differs from the pinned file")
    tmp.rename(dest)


def download(bench: str, raw: Path, xvr_parser: Path | None = None) -> None:
    """Fetch (once) and check every pinned source file the benchmark needs."""
    for rel in NEEDS[bench]:
        key, path, sha = FILES[rel]
        dest = raw / rel
        if not dest.exists():
            print(f"  downloading {REPO[key]}/{path}", flush=True)
            _fetch(f"{HF}/{REPO[key]}/resolve/{REV[key]}/{path}", dest, sha)
        if _sha_file(dest) != sha:
            raise SystemExit(f"{dest}: sha256 differs from the pinned file; delete it and run prepare again")
    if bench == "xvr":
        dest = raw / "xvr/regex_answer_parser.py"
        if not dest.exists():
            if xvr_parser:
                dest.write_bytes(Path(xvr_parser).read_bytes())
            elif XVR_PARSER_URL:
                _fetch(XVR_PARSER_URL, dest, XVR_PARSER_SHA)
            else:
                raise SystemExit("XVR needs the authors' evaluation/regex_answer_parser.py: pass --xvr-parser PATH")
        if _sha_file(dest) != XVR_PARSER_SHA:
            dest.unlink()
            raise SystemExit("the XVR answer parser differs from the pinned file")


# ---------------------------------------------------------------- building the test files
def _row(rid, content, meta):
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}],
            "_meta": {"id": rid, **meta}}


def _save_png(img, out: Path, rel: str) -> str:
    """Re-encode as lossless RGB PNG (what was sent for SAT synthetic, XVR, RefSpatial and RoboSpatial)."""
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out / rel)
    return rel


def _save_bytes(data: bytes, out: Path, stem: str) -> str:
    """Write the original image bytes unchanged (CV-Bench, SAT real)."""
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        im.verify()
        ext = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}[im.format]
    rel = f"{stem}.{ext}"
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    (out / rel).write_bytes(data)
    return rel


def _save_upright(data: bytes, out: Path, stem: str) -> str:
    """Original bytes, unless an EXIF orientation needs fixing (then rotated upright, saved without EXIF)."""
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as im:
        fmt = im.format
        rel = stem + {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[fmt]
        (out / rel).parent.mkdir(parents=True, exist_ok=True)
        if im.getexif().get(0x0112) not in (None, 1):
            ImageOps.exif_transpose(im).save(out / rel, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
        else:
            (out / rel).write_bytes(data)
    return rel


def _parquet(p: Path) -> list[dict]:
    import pyarrow.parquet as pq
    return pq.read_table(p).to_pylist()


def _mc_text(question, opts, letters):
    return question + "\n" + "\n".join(f"{c}. {v}" for c, v in zip(letters, opts)) + "\n" + SUFFIX


def build_sat(raw, out, synthetic: bool):
    from PIL import Image
    name = "sat_synthetic" if synthetic else "sat_real"
    rows = []
    for i, r in enumerate(_parquet(raw / ("sat/SAT_val.parquet" if synthetic else "sat/SAT_test.parquet"))):
        opts = ast.literal_eval(r["answers"]) if isinstance(r["answers"], str) else list(r["answers"])
        assert len(opts) == 2 and r["correct_answer"] in opts, (i, opts)
        if synthetic:
            paths = [_save_png(Image.open(io.BytesIO(b)), out, f"images/{name}/{i}_{k}.png")
                     for k, b in enumerate(r["image_bytes"])]
        else:
            paths = [_save_bytes(b, out, f"images/{name}/{i}_{k}") for k, b in enumerate(r["image_bytes"])]
        for order in (0, 1):
            o = opts if order == 0 else opts[::-1]
            content = [{"type": "image", "image": p} for p in paths] + [{"type": "text", "text": _mc_text(r["question"], o, "AB")}]
            rows.append(_row(f"{'sat' if synthetic else 'satreal'}_{i}_{order}", content,
                             {"answer": "AB"[o.index(r["correct_answer"])], "allowed": ["A", "B"], "item": i,
                              "qtype": r["question_type"]}))
    return rows


XVR_TASKS = {"task1": ("temporal_verification", list("123456")), "task2": ("cross_scenario_localization", list("456")),
             "task3": ("directional_view_localization", list("123456")),
             "task4": ("language_conditioned_localization", list("123456")),
             "task6": ("spatial_verification", list("123456")),
             "task9": ("point_correspondence", ["blue", "green", "purple", "red", "yellow"]),
             "task10": ("directional_correspondence", ["blue", "green", "red", "yellow"]),
             "task11": ("viewpoint_localization", list("123456"))}


def build_xvr(raw, out):
    from PIL import Image
    items = [json.loads(x) for x in (raw / "xvr/xvr_eval.jsonl").read_text(encoding="utf-8").splitlines() if x]
    need = {b["image_url"]["url"] for x in items for b in x["prompt_blocks"] if b["type"] == "image_url"}
    got = {}
    for shard in ("xvr/images_038.tar", "xvr/images_039.tar"):
        with tarfile.open(raw / shard) as tf:
            for m in tf:
                name = "images/" + m.name.split("/")[-1]
                if m.isfile() and name in need:
                    data = tf.extractfile(m).read()
                    h = hashlib.sha256(data).hexdigest()
                    if name in got:
                        assert got[name][1] == h, name
                        continue
                    rel = f"images/xvr/{Path(name).with_suffix('.png').name}"
                    got[name] = (_save_png(Image.open(io.BytesIO(data)), out, rel), h)
    assert need <= set(got), f"{len(need - set(got))} XVR images missing from the shards"
    rows = []
    for x in items:
        task_name, allowed = XVR_TASKS[x["task"]]
        content = [{"type": "image", "image": got[b["image_url"]["url"]][0]} if b["type"] == "image_url"
                   else {"type": "text", "text": b["text"]} for b in x["prompt_blocks"]]
        gt = str(x["ground_truth_answer"]).strip().lower()
        assert gt in allowed, x["sample_id"]
        rows.append(_row(f"xvr_{x['sample_id']}", content, {"answer": gt, "allowed": allowed, "task": x["task"],
                                                             "task_name": task_name}))
    return rows


REF_FORMAT = (' Answer with a JSON code block of the form ```json\n[{"point_2d": [x, y], "label": "<what it is>"}]\n``` '
              "where x and y are the point's coordinates on a 0-1000 grid over the whole image (0,0 is the top-left).")


def build_robot_scenes(raw, out):
    """All RefSpatial-Bench (277) and RoboSpatial-Home configuration/compatibility (228) rows, before the split."""
    from PIL import Image
    ref, robo = [], []
    for split in ("location", "placement", "unseen"):
        items = _parquet(raw / f"refspatial/{split}.parquet")
        assert len({r["id"] for r in items}) == len(items)
        for r in items:
            img, mask = Image.open(io.BytesIO(r["image"]["bytes"])), Image.open(io.BytesIO(r["mask"]["bytes"]))
            assert img.size == mask.size
            ip = _save_png(img, out, f"images/refspatial/{split}/{r['id']}_image.png")
            mp = f"images/refspatial/{split}/{r['id']}_mask.png"
            mask.save(out / mp)
            ref.append(_row(f"{split}_{r['id']}_C", [{"type": "image", "image": ip}, {"type": "text",
                            "text": "Locate the points of " + r["object"] + "." + REF_FORMAT}],
                            {"split": split, "mask": mp, "object": r["object"]}))
    for split in ("configuration", "compatibility"):
        for i, r in enumerate(_parquet(raw / f"robospatial/{split}.parquet")):
            p = _save_png(Image.open(io.BytesIO(r["img"]["bytes"])), out, f"images/robospatial/{split}_{i}.png")
            ans = r["answer"].strip().lower()
            assert ans in ("yes", "no")
            robo.append(_row(f"robosp_{split}_{i}", [{"type": "image", "image": p}, {"type": "text", "text": r["question"]}],
                             {"answer": ans, "allowed": ["yes", "no"], "split": split}))
    return ref, robo


def heldout_split(ref, robo) -> tuple[list[str], list[str]]:
    """(dev ids, test ids): ~1/3 dev by image, per benchmark split, seed 20261221 (an image is never in both)."""
    image_of = lambda r: tuple(c["image"] for c in r["messages"][1]["content"] if c["type"] == "image")
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for bench, rows in (("refspatial", ref), ("robosp", robo)):
        for r in rows:
            groups[(bench, r["_meta"]["split"])][image_of(r)].append(r)
    rng, assigned, dev, test = random.Random(HELDOUT_SEED), {}, [], []
    for key in sorted(groups):
        imgs = sorted(groups[key])
        rng.shuffle(imgs)
        n_dev = round(len(imgs) * HELDOUT_DEV_FRAC)
        for j, img in enumerate(imgs):
            assigned.setdefault(img, "dev" if j < n_dev else "test")
        for img in imgs:
            (dev if assigned[img] == "dev" else test).extend(groups[key][img])
    dev_ids, test_ids = sorted(r["_meta"]["id"] for r in dev), sorted(r["_meta"]["id"] for r in test)
    assert not set(dev_ids) & set(test_ids) and len(dev_ids) + len(test_ids) == len(ref) + len(robo)
    return dev_ids, test_ids


def _interleave(text, paths):
    n = text.count("<image>")
    if n == 0:
        return [{"type": "image", "image": p} for p in paths] + [{"type": "text", "text": text}]
    assert n == len(paths)
    out = []
    for i, b in enumerate(text.split("<image>")):
        if b:
            out.append({"type": "text", "text": b})
        if i < n:
            out.append({"type": "image", "image": paths[i]})
    return out


def _finish(parts):
    if parts[-1]["type"] == "text":
        parts[-1]["text"] = parts[-1]["text"].rstrip() + "\n" + SUFFIX
    else:
        parts.append({"type": "text", "text": SUFFIX})
    return parts


def build_mmsi(raw, out):
    rows = []
    for i, r in enumerate(_parquet(raw / "mmsi/MMSI_Bench.parquet")):
        q, ans = r["question"], r["answer"].strip()
        allowed = sorted(set(re.findall(r"(?:^|[ ,])([A-H]):", q.split("Options:")[-1])))
        if allowed != ["A", "B", "C", "D"] or ans not in allowed:
            continue
        paths = [_save_upright(b if isinstance(b, bytes) else b["bytes"], out, f"images/mmsi/{r['id']}_{k}")
                 for k, b in enumerate(r["images"])]
        rows.append(_row(f"mmsi_{r['id']}", _finish(_interleave(q, paths)),
                         {"answer": ans, "allowed": allowed, "qtype": r["question_type"]}))
    return rows


def _spin_letters(text):
    m = re.findall(r"\(([A-H](?:\s*,\s*(?:or\s+|and\s+)?[A-H]|\s+(?:or|and)\s+[A-H])+)\)", text)
    if m:
        return sorted(set(re.findall(r"[A-H]", m[-1])))
    return sorted(set(re.findall(r"(?:^|\n)\s*\(?([A-H])[\):.]", text)))


def build_spin(raw, out):
    data = [json.loads(x) for x in (raw / "spin/test.jsonl").read_text().splitlines() if x]
    zf = zipfile.ZipFile(raw / "spin/images.zip")
    by_base = {}
    for n in zf.namelist():           # by basename only: no path from the archive is written
        if not n.endswith("/") and "__MACOSX" not in n:
            assert Path(n).name not in by_base, n
            by_base[Path(n).name] = n
    written, rows = {}, []
    for i, r in enumerate(data):
        ans, allowed = r["answer"].strip(), _spin_letters(r["problem"])
        if not allowed or ans not in allowed:
            continue
        paths = []
        for src in r["images"]:
            base = Path(src).name
            if base not in written:
                written[base] = _save_upright(zf.read(by_base[base]), out, f"images/spinbench/{Path(base).stem}")
            paths.append(written[base])
        rows.append(_row(f"spin_{i}", _finish(_interleave(r["problem"], paths)),
                         {"answer": ans, "allowed": allowed, "qtype": r["metadata"]["task_type"]}))
    return rows


def build_cvbench(raw, out, dim):
    rows = []
    for i, r in enumerate(_parquet(raw / f"cvbench/test_{dim}.parquet")):
        opts = [str(o) for o in (ast.literal_eval(r["choices"]) if isinstance(r["choices"], str) else r["choices"])]
        ans = r["answer"].strip()
        assert len(ans) == 3 and ans[0] == "(" and ans[2] == ")"
        letters = [chr(65 + k) for k in range(len(opts))]
        path = _save_bytes(r["image"]["bytes"], out, f"images/cvbench_{dim}/{i}_{r['idx']}")
        rows.append(_row(f"cvb{dim}_{i}", [{"type": "image", "image": path},
                                            {"type": "text", "text": _mc_text(r["question"], opts, letters)}],
                         {"answer": ans[1], "allowed": letters, "qtype": r["task"], "source": r["source"]}))
    return rows


def build(bench: str, raw: Path, out: Path, shipped: Path) -> list[dict]:
    """The test rows of one benchmark; images are written under out/images/<bench>/."""
    if bench in ("refspatial", "refspatial_unseen", "robospatial"):
        ref, robo = build_robot_scenes(raw, out)
        _, test = heldout_split(ref, robo)
        assert test == json.loads((shipped / "heldout_test_ids.json").read_text()), "held-out test ids differ"
        test = set(test)
        if bench == "robospatial":
            return [r for r in robo if r["_meta"]["id"] in test]
        keep = ("unseen",) if bench == "refspatial_unseen" else ("location", "placement")
        return [r for r in ref if r["_meta"]["id"] in test and r["_meta"]["split"] in keep]
    return {"sat_synthetic": lambda: build_sat(raw, out, True), "sat_real": lambda: build_sat(raw, out, False),
            "xvr": lambda: build_xvr(raw, out), "mmsi": lambda: build_mmsi(raw, out),
            "spinbench": lambda: build_spin(raw, out), "cvbench_2d": lambda: build_cvbench(raw, out, "2d"),
            "cvbench_3d": lambda: build_cvbench(raw, out, "3d")}[bench]()


def write_test_file(bench: str, rows: list[dict], path: Path) -> tuple[bool, str]:
    assert len({r["_meta"]["id"] for r in rows}) == len(rows)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    return sha == TEST_SHA256[bench], sha


# ---------------------------------------------------------------- prompts
WEBP_ABOVE, MAX_SEND_BYTES = 11_000_000, 11_460_366


def image_part(path: Path) -> dict:
    """An image as a data-URL part; files over 11 MB are sent as pixel-identical lossless WebP."""
    import base64
    from PIL import Image
    raw = path.read_bytes()
    with Image.open(io.BytesIO(raw)) as im:
        if im.getexif().get(0x0112) not in (None, 1):
            raise ValueError(f"{path}: EXIF orientation")
        if len(raw) <= WEBP_ABOVE:
            mime, data = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}.get(im.format, "image/png"), raw
        else:
            rgb = im.convert("RGBA") if im.mode in ("RGBA", "LA", "PA", "P") else im.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="WEBP", lossless=True, quality=100, method=4, exact=True)
            data, mime = buf.getvalue(), "image/webp"
            with Image.open(io.BytesIO(data)) as w:
                if w.size != im.size or w.convert(rgb.mode).tobytes() != rgb.tobytes():
                    raise ValueError(f"{path}: WebP not pixel-identical")
    if len(data) > MAX_SEND_BYTES:
        raise ValueError(f"{path}: {len(data)} bytes to send, above {MAX_SEND_BYTES}")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode()}}


def messages(bench: str, row: dict, base: Path) -> list[dict]:
    """OpenAI-style messages for one row (images relative to the test file's folder)."""
    out = []
    for m in row["messages"]:
        if isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m["content"]})
        else:
            out.append({"role": m["role"], "content": [image_part(base / p["image"]) if p["type"] == "image"
                                                        else {"type": "text", "text": p["text"]} for p in m["content"]]})
    return out


# ---------------------------------------------------------------- scoring
EMPTY_THINK = re.compile(r"<think>\s*</think>")


def extract(text, allowed):
    """The lenient answer rule (module docstring); allowed answers match as whole words."""
    text = EMPTY_THINK.sub("", text or "")
    flags = 0 if all(len(x) == 1 and x.isupper() for x in allowed) else re.IGNORECASE
    alt = "|".join(map(re.escape, allowed))
    m = re.search(r"<answer>\s*(?:image\s*)?(" + alt + r")\s*</answer>", text, flags)
    if m:
        return m.group(1).lower() if flags else m.group(1)
    m = list(re.finditer(r"(?i:answer\s*(?:is|:)\s*\**\s*(?:image\s*|option\s*)?)(" + alt + r")(?![A-Za-z0-9])", text, flags))
    if m:
        return m[-1].group(1).lower() if flags else m[-1].group(1)
    hits = [h.lower() if flags else h for h in re.findall(r"(?<![A-Za-z0-9])(" + alt + r")(?![A-Za-z0-9])", text, flags)]
    if not hits:
        return None
    if len(set(hits)) == 1:
        return hits[0]
    s = re.match(r"\s*\**\s*(?:image\s*)?(" + alt + r")(?![A-Za-z0-9])", text, flags)
    if s:
        return s.group(1).lower() if flags else s.group(1)
    return hits[-1]


_XVR = {}


def load_xvr_parser(raw: Path | None = None):
    """The XVR authors' parser module (sha256 checked); prepare puts it in data/eval/raw/xvr/."""
    path = Path(raw or Path(__file__).resolve().parent / "data" / "eval" / "raw") / "xvr/regex_answer_parser.py"
    if path not in _XVR:
        if _sha_file(path) != XVR_PARSER_SHA:
            raise SystemExit(f"{path}: not the pinned XVR answer parser")
        spec = importlib.util.spec_from_file_location("xvr_official_parser", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _XVR[path] = mod
    return _XVR[path]


def answer_of(text: str, meta: dict) -> str | None:
    """Training reward's answer (meta = a training row's _meta, bench "sat" or "xvr"): empty think pair dropped, the
    inside of an <answer> tag if present; XVR: official parser, lower-cased; SAT: the lenient rule."""
    text = EMPTY_THINK.sub("", text or "")
    m = re.search(r"(?s)<answer>(.*?)</answer>", text)
    if m:
        text = m.group(1).strip()
    if meta["bench"] == "xvr":
        p = load_xvr_parser().parse_answer(text, "single_choice", meta["task_name"])
        return None if p is None else str(p).strip().lower()
    return extract(text, meta["allowed"])


def correct(text: str, finish_reason: str, meta: dict) -> bool:
    """A training reply is right only if it stopped on its own and its answer equals meta["answer"] (exact match;
    XVR answers are lower-case, SAT letters upper-case, as in the training rows)."""
    return finish_reason == "stop" and answer_of(text, meta) == meta["answer"]


def status(r: dict | None) -> str:
    if r is None:
        return "missing"
    if "error" in r or r.get("finish_reason") == "error":
        return "error"
    if r.get("finish_reason") != "stop":
        return "cut"
    if (r.get("reasoning") or "").strip() or "<think>" in EMPTY_THINK.sub("", r.get("reply") or ""):
        return "thinking"
    return "ok"


def _points(text, width, height):
    """RefSpatial: points of the first ``` code block, a JSON list of {"point_2d": [x, y]} on a 0-1000 grid."""
    import numpy as np
    m = re.search(r"```(?:\w+)?\n(.*?)```", text, re.DOTALL)
    if not m:
        return np.empty((0, 2), dtype=int)
    try:
        data = json.loads(m.group(1).strip())
    except json.JSONDecodeError:
        return np.empty((0, 2), dtype=int)
    pts = []
    for item in data if isinstance(data, list) else [data]:
        if isinstance(item, dict) and isinstance(item.get("point_2d"), list) and len(item["point_2d"]) == 2:
            xn, yn = item["point_2d"]
            pts.append((int(xn / 1000 * width), int(yn / 1000 * height)))
    return np.array(pts)


def point_score(reply, mask_path: Path) -> float:
    """Official RefSpatial metric: share of the points inside the mask (outside the image counts 0; none -> 0)."""
    import numpy as np
    from PIL import Image
    mask = np.array(Image.open(mask_path)) / 255.
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    mask = (mask > 0).astype(np.uint8)
    pts = _points(reply, mask.shape[1], mask.shape[0])
    if len(pts) == 0:
        return 0.0
    pts = pts.astype(int)
    ok = (pts[:, 0] >= 0) & (pts[:, 0] < mask.shape[1]) & (pts[:, 1] >= 0) & (pts[:, 1] < mask.shape[0])
    return float(np.concatenate([mask[pts[ok, 1], pts[ok, 0]], np.zeros(len(pts) - ok.sum())]).mean())


def score_items(bench: str, rows: list[dict], replies: dict, base: Path) -> list[dict]:
    """One scored unit per question: {"id", "correct" (0/1; RefSpatial a share 0-1), "status", ...}."""
    out = []
    for row in rows:
        m, r = row["_meta"], replies.get(row["_meta"]["id"])
        st, text = status(r), EMPTY_THINK.sub("", (r or {}).get("reply") or "")
        if bench in ("refspatial", "refspatial_unseen"):
            v = 0.0
            if st == "ok":
                try:
                    v = point_score(text, base / m["mask"])
                except (ImportError, OSError):   # missing numpy/Pillow or mask file: stop, never score it as 0
                    raise
                except Exception:   # noqa: BLE001  an unreadable reply scores 0
                    v = 0.0
            out.append({"id": m["id"], "correct": v, "status": st})
            continue
        if bench == "xvr":
            p = None
            if st == "ok":
                p = load_xvr_parser(base / "raw").parse_answer(text, "single_choice", m["task_name"])
                p = None if p is None else str(p).strip().lower()
        else:
            p = extract(text, m["allowed"]) if st == "ok" else None
        out.append({"id": m["id"], "correct": float(p == m["answer"]), "status": st, "item": m.get("item"),
                    "qtype": m.get("qtype"), "source": m.get("source")})
    if bench in CIRCULAR:       # a question counts only if both option orders are right
        pairs = collections.defaultdict(list)
        for it in out:
            pairs[(it["item"], it["qtype"])].append(it)
        out = [{"id": f"{bench}_{k[0]}", "correct": float(len(v) == 2 and all(x["correct"] for x in v)),
                "status": ",".join(sorted({x["status"] for x in v}))} for k, v in pairs.items()]
    return out


def summary(bench: str, items: list[dict]) -> dict:
    n = len(items)
    s = {"n": n, "score": round(100 * sum(i["correct"] for i in items) / n, 2),
         "correct": round(sum(i["correct"] for i in items), 2),
         "not_ok": dict(collections.Counter(x for i in items for x in i["status"].split(",") if x != "ok"))}
    if bench == "cvbench_2d" and {i["source"] for i in items} >= {"ADE20K", "COCO"}:   # official CV-Bench 2D = mean of the ADE20K and COCO accuracies
        acc = {src: 100 * sum(i["correct"] for i in items if i["source"] == src) /
                    sum(i["source"] == src for i in items) for src in ("ADE20K", "COCO")}   # rounded once, below
        s["official"] = round((acc["ADE20K"] + acc["COCO"]) / 2, 2)
    return s
