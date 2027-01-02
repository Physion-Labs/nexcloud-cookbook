"""Build the GUI-grounding data: Qwen4 tool-call SFT JSONL (screenshots resized to <= 2,048 image tokens) and the
dev and test files (full-resolution screenshots) of six public benchmarks.

Free and local: no NexCloud call. The only network use is Hugging Face and GitHub, at pinned revisions.

What it does
1. Downloads each source at a pinned revision into <out>/raw/<source>/ and keeps a file only if its size and hash
   match the revision's file list (Git LFS sha256, else git blob sha1). About 11.7 GB:
     groundgui       PrentisAI/GroundGUI_RL @ 6ecc9081 (HF, 10 parquet files, 5.1 GB)      training, dev and test
     screenspot_pro  likaixin/ScreenSpot-Pro @ 210e78d3 (HF, 3.4 GB)                         test
     screenspot_v2   OS-Copilot/ScreenSpot-v2 @ 5efbb1f1 (HF, 1.3 GB)                        test
     mmbench_gui     OpenGVLab/MMBench-GUI @ e27757e3, L2 only (HF, 1.1 GB)                  test
     ui_vision       ServiceNow/ui-vision @ 766c66ae, element grounding (HF, 0.7 GB)         test
     osworld_g       xlang-ai/OSWorld-G @ daa6bd8e (GitHub, 0.1 GB)                          test
2. Splits GroundGUI by app (seed 20261203; whole apps only, so no app is in two splits): test = the first apps of a
   seeded shuffle until >= 15% of prompts (13 apps, 2,005 prompts), dev = the next apps until >= 10% (10 apps, 1,354),
   train = the other 64 apps (9,241 prompts on 8,137 screenshots). Train or dev prompts whose screenshot also occurs
   in a later-listed split are dropped (0 in practice).
3. Builds the six test sets, one row per item, boxes in absolute pixels [x1, y1, x2, y2]. ScreenSpot-Pro keeps 1,575
   of 1,581 items and UI-Vision 5,476 of 5,479 (invalid boxes, or screenshots over NexCloud's 20 MB image limit);
   the other sets keep every item. OSWorld-G's 40 polygon targets are scored point-in-polygon; its 54 refusal items
   cannot be answered with a click.
4. Resizes each training screenshot once (Qwen smart_resize, factor 32, at most 2,048 x 32 x 32 pixels, i.e. at most
   2,048 image tokens; transparency composited on white; Pillow BICUBIC; PNG). NexCloud's training reads images at
   <= 2,048 tokens (job setting image_tokens 2048), so the model trains on exactly these pixels. Evaluation sends the
   ORIGINAL screenshots (full resolution, up to 4K).
5. Writes one training sample per instruction, in Qwen4's own tool-call format:
     system    = SYSTEM_PROMPT below (the computer_use tool, left_click only, coordinates on a 1000 x 1000 grid)
     user      = [{"type": "image", "image": "sft_images_train_q4v2_g2048/<sha256>.png"}, {"type": "text", "text": <instruction>}]
     assistant = <tool_call> left_click at the centre of the gold box, on the 0-1000 grid (integers) </tool_call>
   Every target is read back with evaluate.py's parser and must land in its gold box (100%).

Output (in --out):
  train.jsonl + sft_images_train_q4v2_g2048/    upload this (train.py does)
  dev.jsonl, test.jsonl                          evaluation files with a "_meta" field (id, box, size, ...); never upload
  groundgui_images/, raw/                        original screenshots (dev/test images are read from here)
  stats.json                                     counts, checks and sha256 of every output
Disk: about 20 GB at the end.
Time: about 1 h on 4 cores, depending on bandwidth (estimate).

Run from the repository root (--out defaults to recipes/gui_grounding/data/gui):
  python recipes/gui_grounding/data.py
With the pinned packages train.jsonl is byte-identical to the one behind README.md; stats.json says whether it matches.

Licences: see README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import re
import sys
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as ev  # noqa: E402  (parser and scorer, for the round-trip and control checks)

SOURCES = {
    "groundgui": {"hf": "PrentisAI/GroundGUI_RL", "rev": "6ecc90819dca07dc92d69d6ec8df4a951c9715d2",
                  "keep": lambda p: p.startswith("data/") and p.endswith(".parquet")},
    "screenspot_pro": {"hf": "likaixin/ScreenSpot-Pro", "rev": "210e78d3844251110bff86c95835ebd37a6930fa",
                       "keep": lambda p: p.startswith("annotations/") and p.endswith(".json") or p.startswith("images/")},
    "screenspot_v2": {"hf": "OS-Copilot/ScreenSpot-v2", "rev": "5efbb1f1b5463a575f2eb7bc30fe29e49c15f93c",
                      "keep": lambda p: p.endswith(".json") or p == "screenspotv2_image.zip"},
    "mmbench_gui": {"hf": "OpenGVLab/MMBench-GUI", "rev": "e27757e3910e0d5995b811f916b509b4e34a4690",
                    "keep": lambda p: p in ("L2_annotations.json", "MMBench-GUI-OfflineImages.zip")},
    "ui_vision": {"hf": "ServiceNow/ui-vision", "rev": "766c66aeffef16608d4916525902d9fb2598d7ce",
                  "keep": lambda p: p.startswith(("annotations/element_grounding/", "images/element_grounding/"))},
    "osworld_g": {"gh": "xlang-ai/OSWorld-G", "rev": "daa6bd8e0e629f0917ad2984df930bf0bd967540",
                  "keep": lambda p: p in ("benchmark/OSWorld-G.json", "benchmark/classification_result.json")
                  or p.startswith("benchmark/images/")},
}
UA = {"User-Agent": "dataset-fetch/1.0"}

SPLIT_SEED, TEST_FRAC, DEV_FRAC = 20261203, 0.15, 0.10
FACTOR, GRID = 32, 2048                               # <= 2,048 image tokens (32 x 32 pixels each)
MAX_PIXELS, MIN_PIXELS = GRID * FACTOR * FACTOR, 4 * FACTOR * FACTOR
TRAIN_IMAGES = "sft_images_train_q4v2_g2048"         # folder name as in our runs (keeps train.jsonl byte-identical)
TRAIN_SHA256 = "03223cea848cfd5b10bdf35a0e6ef06886c722d0b974207c2989700e604e7d63"   # train.jsonl of our runs
MAX_BYTES, MAX_MP, MAX_RATIO = 20 * 1000**2, 36_000_000, 200   # NexCloud image limits
CLAMP_PX = 2.0
TEST_SETS = ["groundgui", "osworld_g", "screenspot_v2", "screenspot_pro", "mmbench_gui_l2", "ui_vision"]
EXPECTED = {"train": 9241, "dev": 1354, "groundgui": 2005, "osworld_g": 564, "screenspot_v2": 1272,
            "screenspot_pro": 1575, "mmbench_gui_l2": 3594, "ui_vision": 5476}

# The system prompt of every request (training and evaluation), byte for byte.
SYSTEM_PROMPT = r"""You are a helpful assistant.
Click the UI element described; answer with a single left_click.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse and keyboard to interact with a computer, and take screenshots.\n* This is an interface to a desktop GUI. You do not have access to a terminal or applications menu. You must click on desktop icons to start applications.\n* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.\n* The screen's resolution is 1000x1000.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\n* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.", "enum": ["left_click"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=mouse_move`, `action=left_click`, `action=left_click_drag`, `action=right_click`, `action=middle_click`, `action=double_click`, and `action=triple_click`.", "type": "array"}, "coordinate2": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to drag the cursor to. Required only by `action=left_click_drag`.", "type": "array"}}, "required": ["action"], "type": "object"}}}
</tools>

If you choose to call a function, use exactly this format:
<tool_call>
<function={function-name}>
<parameter={parameter-name}>
{parameter-value}
</parameter>
</function>
</tool_call>"""
SYSTEM_PROMPT_SHA256 = "98ec2eead9a10da6542081024786a1a0b329f908cc536c1a85f9ab74f22c80ed"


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


def reply(x: int, y: int) -> str:
    """The training target: Qwen4's native tool call, one left_click on the 0-1000 grid."""
    return ("<tool_call>\n<function=computer_use>\n<parameter=action>\nleft_click\n</parameter>\n"
            "<parameter=coordinate>\n[%d, %d]\n</parameter>\n</function>\n</tool_call>" % (x, y))


def click(box, size) -> tuple[int, int]:
    """Centre of the gold box on the 0-1000 grid, rounded to integers."""
    x1, y1, x2, y2 = box
    w, h = size
    return round((x1 + x2) / 2 / w * 1000), round((y1 + y2) / 2 / h * 1000)


# ------------------------------------------------------------------ downloads -----------------------------------
def _get(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
        return r.read(), r.headers


def file_list(cfg: dict) -> dict:
    """{path: {size, lfs_sha256 | git_sha1}} of the pinned revision (HF tree API, paginated; GitHub git tree)."""
    files = {}
    if "hf" in cfg:
        url = f"https://huggingface.co/api/datasets/{cfg['hf']}/tree/{cfg['rev']}?recursive=true&expand=true"
        while url:
            body, hd = _get(url)
            for x in json.loads(body):
                if x["type"] == "file" and cfg["keep"](x["path"]):
                    files[x["path"]] = {"size": x["size"], "lfs_sha256": (x.get("lfs") or {}).get("oid"),
                                        "git_sha1": x.get("oid")}
            m = re.search(r'<([^>]+)>;\s*rel="next"', hd.get("Link") or "")
            url = m.group(1) if m else None
    else:
        body, _ = _get(f"https://api.github.com/repos/{cfg['gh']}/git/trees/{cfg['rev']}?recursive=1")
        tree = json.loads(body)
        check(not tree["truncated"], "GitHub tree truncated")
        for x in tree["tree"]:
            if x["type"] == "blob" and cfg["keep"](x["path"]):
                files[x["path"]] = {"size": x["size"], "lfs_sha256": None, "git_sha1": x["sha"]}
    return files


def _ok(path: Path, v: dict) -> bool:
    if not path.exists() or path.stat().st_size != v["size"]:
        return False
    if v.get("lfs_sha256"):
        return sha256_file(path) == v["lfs_sha256"]
    h = hashlib.sha1(b"blob %d\0" % v["size"])
    h.update(path.read_bytes())
    return h.hexdigest() == v["git_sha1"]


def download(name: str, raw: Path, threads: int = 4) -> Path:
    """Fetch every kept file of the source's pinned revision into raw/<name>/; skip files already verified."""
    cfg, dst = SOURCES[name], raw / name
    dst.mkdir(parents=True, exist_ok=True)
    lf = dst / "file_list.json"
    if not lf.exists():
        lf.write_text(json.dumps({"revision": cfg["rev"], "files": file_list(cfg)}, indent=0))
    files = json.loads(lf.read_text())["files"]
    check(files, f"{name}: empty file list")

    def fetch(item):
        path, v = item
        out = (dst / path).resolve()
        check(out.is_relative_to(dst.resolve()) and ".." not in Path(path).parts, path)
        if _ok(out, v):
            return path, None
        out.parent.mkdir(parents=True, exist_ok=True)
        part, q = out.with_name(out.name + ".part"), urllib.parse.quote(path)
        url = (f"https://huggingface.co/datasets/{cfg['hf']}/resolve/{cfg['rev']}/{q}" if "hf" in cfg
               else f"https://github.com/{cfg['gh']}/raw/{cfg['rev']}/{q}")
        err = None
        for _ in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, \
                        open(part, "wb") as f:
                    while c := r.read(1 << 22):
                        f.write(c)
                if not _ok(part, v):
                    raise ValueError("size/hash differs from the pinned revision")
                part.replace(out)
                return path, None
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
        part.unlink(missing_ok=True)
        return path, err

    print(f"[{name}] {len(files)} files, {sum(v['size'] for v in files.values()) / 1e9:.2f} GB", flush=True)
    with ThreadPoolExecutor(threads) as ex:
        bad = [(p, e) for p, e in ex.map(fetch, files.items()) if e]
    check(not bad, f"{name}: {len(bad)} files failed, e.g. {bad[:3]}")
    return dst


def extract_images(zpath: Path, dst: Path) -> None:
    """Extract the .png/.jpg members of a zip once (no absolute or '..' paths, no links)."""
    done = dst / ".extracted_ok"
    if done.exists():
        return
    with zipfile.ZipFile(zpath) as zf:
        for i in zf.infolist():
            n = i.filename
            link = (i.external_attr >> 16) & 0o170000 == 0o120000
            if i.is_dir() or n.startswith("/") or ".." in Path(n).parts or link \
                    or Path(n).suffix.lower() not in (".png", ".jpg", ".jpeg"):
                continue
            out = (dst / n).resolve()
            check(out.is_relative_to(dst.resolve()), n)
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(i) as f, open(out, "wb") as g:
                while c := f.read(1 << 22):
                    g.write(c)
    done.write_text("ok\n")


# ------------------------------------------------------------------ GroundGUI splits ----------------------------
def groundgui_splits(src: Path, out: Path) -> dict[str, list[dict]]:
    """Rows of the app-disjoint train / dev / test splits; screenshots written once as groundgui_images/<sha256>.<ext>."""
    import pyarrow.parquet as pq
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 200_000_000
    img_dir = out / "groundgui_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows, seen = [], {}
    for f in sorted((src / "data").glob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            check(len(r["images"]) == 1, r["sample_id"])
            b = r["images"][0]["bytes"]
            h = hashlib.sha256(b).hexdigest()
            if h not in seen:
                with Image.open(io.BytesIO(b)) as im:
                    ext, size = {"PNG": "png", "JPEG": "jpg"}.get(im.format, "bin"), list(im.size)
                p = img_dir / f"{h}.{ext}"
                if not p.exists():
                    p.write_bytes(b)
                seen[h] = (p.name, size)
            extra = json.loads(r["additional_paras"])
            user = [m["content"] for m in r["messages"] if m["role"] == "user"]
            check(len(user) == 1 and user[0].startswith("<image>\n"), r["sample_id"])
            box = r["solution"]["arguments"]["coordinate"]
            check(len(box) == 4 and box[0] < box[2] and box[1] < box[3], r["sample_id"])
            check(list(extra["image_size"]) == seen[h][1], r["sample_id"])
            rows.append({"sample_id": r["sample_id"], "app": extra["app"], "instruction": user[0][len("<image>\n"):],
                         "image": f"groundgui_images/{seen[h][0]}", "image_sha256": h,
                         "image_size": extra["image_size"], "box_xyxy": box})
    n, per_app = len(rows), Counter(r["app"] for r in rows)
    apps = sorted(per_app)
    random.Random(SPLIT_SEED).shuffle(apps)
    split_of, cnt, i = {}, {"test": 0, "dev": 0}, 0
    for name, frac in (("test", TEST_FRAC), ("dev", DEV_FRAC)):
        while cnt[name] < frac * n:
            split_of[apps[i]] = name
            cnt[name] += per_app[apps[i]]
            i += 1
    for a in apps[i:]:
        split_of[a] = "train"
    by = defaultdict(list)
    for r in rows:
        by[split_of[r["app"]]].append(r)
    test_h, dev_h = {r["image_sha256"] for r in by["test"]}, {r["image_sha256"] for r in by["dev"]}
    final = {"test": by["test"], "dev": [r for r in by["dev"] if r["image_sha256"] not in test_h],
             "train": [r for r in by["train"] if r["image_sha256"] not in test_h | dev_h]}
    for rs in final.values():
        rs.sort(key=lambda r: r["sample_id"])
    return final


# ------------------------------------------------------------------ benchmarks ----------------------------------
def _image_info(p: Path) -> dict:
    from PIL import Image
    with Image.open(p) as im:
        w, h, fmt = *im.size, im.format
    nbytes = p.stat().st_size
    probs = [x for x, bad in (("format", fmt not in ("PNG", "JPEG")), ("over_20MB", nbytes > MAX_BYTES),
                              ("over_36MP", w * h > MAX_MP), ("side_ratio", max(w, h) > MAX_RATIO * min(w, h))) if bad]
    return {"sha256": sha256_file(p), "w": w, "h": h, "problems": probs}


def benchmark_rows(name: str, src: Path, out: Path, dropped: dict) -> list[dict]:
    """One row per item: id, instruction, image (relative to out), image_sha256, size, box (absolute px), box_type,
    official (OSWorld-G geometry), group. Drops/clamps as described in the module docstring (listed in `dropped`)."""
    items = []                                           # (id, instruction, image path, stated size, box, extra)
    if name == "screenspot_v2":
        extract_images(src / "screenspotv2_image.zip", src / "extracted")
        for plat in ("mobile", "desktop", "web"):
            for i, a in enumerate(json.loads((src / f"screenspot_{plat}_v2.json").read_text())):
                x, y, w, h = a["bbox"]
                items.append((f"{plat}_{i}", a["instruction"], src / "extracted/screenspotv2_image" / a["img_filename"],
                              None, [x, y, x + w, y + h], {"group": plat}))
    elif name == "mmbench_gui_l2":
        extract_images(src / "MMBench-GUI-OfflineImages.zip", src / "extracted")
        for a in json.loads((src / "L2_annotations.json").read_text()):
            w, h = a["image_size"]
            x1, y1, x2, y2 = a["bbox"]
            items.append((f"l2_{a['index']}", a["instruction"],
                          src / "extracted/offline_images" / a["platform"] / a["image_path"], [w, h],
                          [x1 * w, y1 * h, x2 * w, y2 * h], {"group": a["grounding_type"], "platform": a["platform"]}))
    elif name == "ui_vision":
        for sub in ("basic", "functional", "spatial"):
            path = src / f"annotations/element_grounding/element_grounding_{sub}.json"
            for i, a in enumerate(json.loads(path.read_text())):
                items.append((f"{sub}_{i}", a["prompt_to_evaluate"], src / "images" / a["image_path"], a["image_size"],
                              list(a["bbox"]), {"group": sub, "app": a["platform"]}))
    elif name == "screenspot_pro":
        for af in sorted((src / "annotations").glob("*.json")):
            for a in json.loads(af.read_text()):
                items.append((a["id"], a["instruction"], src / "images" / a["img_filename"], a["img_size"],
                              list(a["bbox"]), {"group": a.get("group"), "app": a["application"], "no_clamp": True}))
    elif name == "osworld_g":
        cls = json.loads((src / "benchmark/classification_result.json").read_text()).get("classified", {})
        cats: dict = {}
        for c, rs in cls.items():
            for r in rs:
                cats.setdefault(r["id"], []).append(c)
        for a in json.loads((src / "benchmark/OSWorld-G.json").read_text()):
            w, h = a["image_size"]
            c = a["box_coordinates"]
            if a["box_type"] == "bbox":
                box = [c[0], c[1], c[0] + c[2], c[1] + c[3]]
                off = box
            elif a["box_type"] == "polygon":
                box, off = [min(c[0::2]), min(c[1::2]), max(c[0::2]), max(c[1::2])], list(c)
            else:                                        # refusal: scored by the official rule, the box is unused
                box, off = [0, 0, 1, 1], None
            box = [max(0.0, min(float(w), box[0])), max(0.0, min(float(h), box[1])),
                   max(0.0, min(float(w), box[2])), max(0.0, min(float(h), box[3]))]
            items.append((a["id"], a["instruction"], src / "benchmark/images" / a["image_path"], [w, h], box,
                          {"box_type": a["box_type"], "official": off, "group": "|".join(sorted(cats.get(a["id"], [])))}))
    info, rows = {}, []
    for iid, instr, p, size, box, extra in items:
        check(p.resolve().is_relative_to(src.resolve()) and p.exists(), f"{name} {iid}: image missing {p}")
        if p not in info:
            info[p] = _image_info(p)
        i = info[p]
        check(size is None or list(size) == [i["w"], i["h"]], f"{name} {iid}: stated size {size} != image")
        x1, y1, x2, y2 = box
        if not extra.get("no_clamp"):                   # sub-pixel float overshoot -> border (listed)
            c = [max(0.0, x1) if x1 >= -CLAMP_PX else x1, max(0.0, y1) if y1 >= -CLAMP_PX else y1,
                 min(float(i["w"]), x2) if x2 <= i["w"] + CLAMP_PX else x2,
                 min(float(i["h"]), y2) if y2 <= i["h"] + CLAMP_PX else y2]
            if c != box:
                dropped.setdefault(f"{name}_clamped", []).append(iid)
                box = c
                x1, y1, x2, y2 = c
        if not (0 <= x1 < x2 <= i["w"] and 0 <= y1 < y2 <= i["h"]):
            dropped.setdefault(f"{name}_box_outside_image", []).append(iid)
            continue
        if i["problems"]:
            dropped.setdefault(f"{name}_image_over_nexcloud_limits", []).append(iid)
            continue
        rows.append({"id": iid, "instruction": instr, "image": str(p.relative_to(out)), "image_sha256": i["sha256"],
                     "size": [i["w"], i["h"]], "box": box, "box_type": extra.get("box_type", "bbox"),
                     "official": extra.get("official"), "group": extra.get("group"), "app": extra.get("app")})
    check(len({r["id"] for r in rows}) == len(rows), f"{name}: duplicate ids")
    return rows


# ------------------------------------------------------------------ resize --------------------------------------
def smart_resize(w: int, h: int) -> tuple[int, int]:
    """Qwen smart_resize (factor 32): sides to multiples of 32, then scaled to <= MAX_PIXELS (or >= MIN_PIXELS)
    keeping the aspect ratio. Returns (w, h)."""
    hb, wb = max(FACTOR, round(h / FACTOR) * FACTOR), max(FACTOR, round(w / FACTOR) * FACTOR)
    if hb * wb > MAX_PIXELS:
        b = math.sqrt(h * w / MAX_PIXELS)
        hb, wb = max(FACTOR, math.floor(h / b / FACTOR) * FACTOR), max(FACTOR, math.floor(w / b / FACTOR) * FACTOR)
    elif hb * wb < MIN_PIXELS:
        b = math.sqrt(MIN_PIXELS / (h * w))
        hb, wb = math.ceil(h * b / FACTOR) * FACTOR, math.ceil(w * b / FACTOR) * FACTOR
    return wb, hb


def resize_one(job: tuple[str, str]) -> dict:
    """(source, output) -> record. RGB (transparency on white), BICUBIC, PNG. Refuses an EXIF rotation (boxes would
    no longer match the pixels) and 16-bit / float images."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 200_000_000
    src, out = Path(job[0]), Path(job[1])
    with Image.open(src) as im:
        check(im.getexif().get(0x0112) in (None, 1), f"{src}: EXIF orientation")
        check(im.mode not in ("I", "I;16", "I;16B", "I;16L", "F"), f"{src}: mode {im.mode}")
        w, h = im.size
        if im.mode in ("RGBA", "LA", "PA", "P") or "transparency" in im.info:
            im = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im)
        im = im.convert("RGB")
        tw, th = smart_resize(w, h)
        if not out.exists():
            tmp = out.with_suffix(".tmp.png")
            im.resize((tw, th), Image.BICUBIC).save(tmp, format="PNG", optimize=False)
            tmp.replace(out)
    with Image.open(out) as o:
        ow, oh = o.size
    check([ow, oh] == [tw, th], f"{out}: size {ow}x{oh} != {tw}x{th}")
    return {"orig": [w, h], "model": [ow, oh], "grid": (ow // FACTOR) * (oh // FACTOR), "sha256": sha256_file(out)}


# ------------------------------------------------------------------ main ----------------------------------------
def write_jsonl(path: Path, rows: list[dict]) -> str:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp = path.with_suffix(".jsonl.part")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def eval_row(set_name: str, r: dict) -> dict:
    return {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": [{"type": "image", "image": r["image"]},
                                                      {"type": "text", "text": r["instruction"]}]}],
            "_meta": {"id": f"{set_name}/{r['id']}", "set": set_name, "image_sha256": r["image_sha256"],
                      "size": r["size"], "box": r["box"], "box_type": r.get("box_type", "bbox"),
                      "official": r.get("official"), "group": r.get("group"), "app": r.get("app")}}


def build(out: Path, workers: int) -> dict:
    raw = out / "raw"
    src = {k: download(k, raw) for k in SOURCES}
    gg = groundgui_splits(src["groundgui"], out)
    dropped: dict = {}
    sets: dict[str, list[dict]] = {}
    for name in TEST_SETS:
        if name == "groundgui":
            rows = gg["test"]
        else:
            rows = benchmark_rows(name, src["mmbench_gui" if name == "mmbench_gui_l2" else name], out, dropped)
        sets[name] = rows
    gg_rows = lambda rs: [{"id": str(r["sample_id"]), "instruction": r["instruction"], "image": r["image"],
                           "image_sha256": r["image_sha256"], "size": r["image_size"], "box": r["box_xyxy"],
                           "app": r["app"]} for r in rs]
    sets["groundgui"], dev = gg_rows(gg["test"]), gg_rows(gg["dev"])
    counts = {"train": len(gg["train"]), "dev": len(dev), **{k: len(v) for k, v in sets.items()}}
    check(counts == EXPECTED, f"counts {counts} != expected {EXPECTED}")

    # leakage: no screenshot in train and any eval set; GroundGUI dev/test apps disjoint from train
    train_sha = {r["image_sha256"] for r in gg["train"]}
    for name, rows in list(sets.items()) + [("dev", dev)]:
        check(not train_sha & {r["image_sha256"] for r in rows}, f"{name}: shares a screenshot with train")
    train_apps = {r["app"] for r in gg["train"]}
    check(not train_apps & {r["app"] for r in gg["dev"] + gg["test"]}, "GroundGUI dev/test share an app with train")

    # resize the training screenshots (<= 2,048 image tokens)
    (out / TRAIN_IMAGES).mkdir(exist_ok=True)
    jobs = {r["image_sha256"]: (str(out / r["image"]), str(out / TRAIN_IMAGES / f"{r['image_sha256']}.png"))
            for r in gg["train"]}
    print(f"resizing {len(jobs)} training screenshots with {workers} workers ...", flush=True)
    with Pool(workers) as pool:
        recs = dict(zip(jobs, pool.map(resize_one, list(jobs.values()), chunksize=16)))
    check(all(v["grid"] <= GRID for v in recs.values()), "an image exceeds 2,048 grid tokens")

    train, round_trip = [], 0
    for r in gg["train"]:
        check(recs[r["image_sha256"]]["orig"] == list(r["image_size"]), f"{r['sample_id']}: size mismatch")
        x, y = click(r["box_xyxy"], r["image_size"])
        target = reply(x, y)
        round_trip += ev.hit(ev.parse_primary(target), {"size": r["image_size"], "box": r["box_xyxy"]})
        train.append({"messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image", "image": f"{TRAIN_IMAGES}/{r['image_sha256']}.png"},
                                         {"type": "text", "text": r["instruction"]}]},
            {"role": "assistant", "content": target}]})
    check(round_trip == len(train), f"round trip: {len(train) - round_trip} targets miss their box")

    # coordinate controls on the eval sets: the gold-box centre must hit (>= 99%), its mirror must not (<= 10%)
    test_rows = [eval_row(n, r) for n in TEST_SETS for r in sets[n]]
    dev_rows = [eval_row("groundgui_dev", r) for r in dev]
    controls = {}
    for name in TEST_SETS + ["groundgui_dev"]:
        rs = [x["_meta"] for x in test_rows + dev_rows if x["_meta"]["set"] == name and x["_meta"]["box_type"] != "refusal"]
        g = sum(ev.hit(ev.parse_primary(reply(*click(m["box"], m["size"]))), m) for m in rs) / len(rs)
        mirrored = sum(ev.hit(ev.parse_primary(reply(*[1000 - v for v in click(m["box"], m["size"])])), m)
                       for m in rs) / len(rs)
        controls[name] = {"gold_hit": round(g, 4), "mirrored_hit": round(mirrored, 4)}
        check(g >= 0.99 and mirrored <= 0.10, f"{name}: coordinate control failed {controls[name]}")

    shas = {"train.jsonl": write_jsonl(out / "train.jsonl", train), "dev.jsonl": write_jsonl(out / "dev.jsonl", dev_rows),
            "test.jsonl": write_jsonl(out / "test.jsonl", test_rows)}
    grid = [recs[r["image_sha256"]]["grid"] for r in gg["train"]]
    stats = {"counts": counts, "train_screenshots": len(recs), "train_apps": len(train_apps),
             "grid_tokens_total": sum(grid), "grid_tokens_median": sorted(grid)[len(grid) // 2],
             "grid_tokens_max": max(grid), "round_trip_hits": round_trip, "controls": controls,
             "dropped_or_clamped": dropped, "sha256": shas,
             "train_matches_reported_runs": shas["train.jsonl"] == TRAIN_SHA256}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="recipes/gui_grounding/data/gui", help="output folder")
    ap.add_argument("--workers", type=int, default=4, help="processes for resizing")
    a = ap.parse_args()
    check(hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() == SYSTEM_PROMPT_SHA256, "SYSTEM_PROMPT changed")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stats = build(out, a.workers)
    print(json.dumps({k: v for k, v in stats.items() if k != "dropped_or_clamped"}, indent=1))
    print("train.jsonl " + ("matches" if stats["train_matches_reported_runs"] else "DIFFERS FROM")
          + " the file behind the reported results (sha256)")
    try:
        from nexcloud.data import check_file
    except ImportError:
        print("nexcloud not installed: skipping NexCloud's local format check")
        return
    r = check_file(out / "train.jsonl")
    print(f"NexCloud format check: ok={r.ok} samples={r.samples} images={r.images}"
          + (f" errors={r.errors[:3]}" if r.errors else ""))


if __name__ == "__main__":
    main()
