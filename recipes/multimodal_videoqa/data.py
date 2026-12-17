"""Build the Perception Test multiple-choice video-QA data as NexCloud image-SFT JSONL (16 frames per clip).

Free and local: no NexCloud call. The only network use is DeepMind's public bucket (annotations, and the videos
unless you pass --videos-dir).

What it does
1. Downloads the official multiple-choice annotations (mc_question_{train,valid}.json, < 1 MB).
2. Splits the clips (seed 0, by clip, so all questions of a clip stay together):
     train = every clip of the official TRAIN split (1,955 clips, 7,392 questions);
     test  = the first 1,000 clips of a seeded shuffle of the official VALID split (3,621 questions);
     dev   = the next 300 valid clips (1,095 questions), for choices such as the learning rate.
   The official test split has no public answers, so a validation subset is the test set here.
3. Gets each needed clip: from --videos-dir (mp4s you downloaded and unzipped yourself), or, by default, straight
   out of DeepMind's zips with HTTP range requests (only the chosen clips, about 45 GB, not the
   whole zips of 26.5 + 70.2 GB listed in the dataset's README), each
   checked against the zip's size and CRC-32 and deleted once its frames are written.
4. Writes 16 frames per clip, at the centres of 16 equal time segments, long side 640 px, JPEG quality 90.
   4- and 8-frame files reuse the same JPEGs (8 = every second frame, 4 = frames 1, 5, 9, 13).
5. Writes one sample per question, image paths relative to the JSONL file (the format in the SDK guide, media.md):
     user:      16 x {"type": "image", "image": "frames/<clip>/fNN.jpg"} + {"type": "text", "text": <question>}
     assistant: "A" | "B" | "C"
   <question> = question, then "A. ..", "B. ..", "C. .." (official option order), then
   "Answer with the option's letter from the given choices directly."

Output (in --out, default recipes/multimodal_videoqa/data):
  train_16f.jsonl            the training file (messages only); train_<n>c_16f.jsonl with --train-clips n
  test_16f.jsonl, dev_16f.jsonl   evaluation files with a "_meta" field (id, answer, options, area); never upload them
  frames/<clip>/f00.jpg .. f15.jpg, stats.json

From the repository root:
  python recipes/multimodal_videoqa/data.py                                  # all train clips, test + dev, 16 frames
  python recipes/multimodal_videoqa/data.py --frames 4,8,16 --train-clips 300,1000,all   # files for other experiments
  python recipes/multimodal_videoqa/data.py --videos-dir ~/perception_test/videos         # mp4s you already have

Dataset: Perception Test (Patraucean et al., NeurIPS 2023 Datasets and Benchmarks, arXiv:2305.13786),
https://github.com/google-deepmind/perception_test, CC BY 4.0.
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import io
import json
import random
import re
import shutil
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "https://storage.googleapis.com/dm-perception-test/zip_data/"
VIDEO_ZIPS = {"train": "train_videos.zip", "valid": "valid_videos.zip"}
ANNOTATION_ZIPS = {"train": "mc_question_train_annotations.zip", "valid": "mc_question_valid_annotations.zip"}

SEED = 0
N_TEST, N_DEV = 1000, 300
FRAMES_EXTRACTED, LONG_SIDE, JPEG_QUALITY = 16, 640, 90
FRAME_SUBSETS = {16: list(range(16)), 8: list(range(1, 16, 2)), 4: [1, 5, 9, 13]}   # nested 4 in 8 in 16
LETTERS = "ABC"
INSTRUCTION = "Answer with the option's letter from the given choices directly."
# the training file behind README.md
EXPECTED_SHA256 = {"train_16f.jsonl": "743ac15ca9f4cb69665d1db92286d237ca09e328741a83060437120d2d2cf0d3"}
VIDEO_ID = re.compile(r"^video_\d+$")
MAX_VIDEO_BYTES = 300 * 1000**2


def check(ok: bool, message) -> None:
    """A safety check that stays on under `python -O` (unlike assert)."""
    if not ok:
        raise RuntimeError(str(message))


# ------------------------------------------------------------------ annotations and splits -----------------------
def download_annotations(ann_dir: Path) -> None:
    """Fetch the two official MC annotation zips and extract mc_question_<split>.json (by name; zip paths unused)."""
    ann_dir.mkdir(parents=True, exist_ok=True)
    for split, name in ANNOTATION_ZIPS.items():
        target = ann_dir / f"mc_question_{split}.json"
        if target.exists():
            continue
        with urllib.request.urlopen(BUCKET + name, timeout=300) as r:
            zf = zipfile.ZipFile(io.BytesIO(r.read()))
        member = next(n for n in zf.namelist() if Path(n).name == target.name)
        tmp = target.with_suffix(".json.part")
        tmp.write_bytes(zf.read(member))
        tmp.replace(target)
        print(f"annotations: {target}")


def load_annotations(ann_dir: Path) -> dict[str, dict]:
    ann = {}
    for split in ("train", "valid"):
        ann[split] = json.loads((ann_dir / f"mc_question_{split}.json").read_text(encoding="utf-8"))
        bad = [v for v in ann[split] if not VIDEO_ID.match(v)]
        check(not bad, f"unexpected clip ids in {split}: {bad[:3]}")
    return ann


def seeded_order(clip_ids) -> list[str]:
    """Sort, then shuffle once with random.Random(0): prefixes of this order give nested subsets."""
    ids = sorted(clip_ids)
    random.Random(SEED).shuffle(ids)
    return ids


def split_clips(ann: dict[str, dict], n_test: int = N_TEST, n_dev: int = N_DEV) -> dict[str, list[str]]:
    """train: all train clips in seeded order; test: the first n_test valid clips of the seeded order; dev: the next
    n_dev. Official train and valid clips never overlap (checked)."""
    train = seeded_order(ann["train"])
    valid = seeded_order(ann["valid"])
    check(n_test + n_dev <= len(valid), f"valid has {len(valid)} clips")
    splits = {"train": train, "test": valid[:n_test], "dev": valid[n_test:n_test + n_dev]}
    check(not set(splits["train"]) & set(valid), "train and valid share a clip")
    return splits


# ------------------------------------------------------------------ samples --------------------------------------
def prompt_text(q: dict) -> str:
    options = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(q["options"]))
    return f"{q['question']}\n{options}\n{INSTRUCTION}"


def make_sample(clip: str, q: dict, frames: list[int], split: str, with_meta: bool) -> dict:
    """One NexCloud chat sample: the clip's frames (paths relative to the JSONL) + the question; answer = a letter."""
    check(len(q["options"]) == 3 and 0 <= q["answer_id"] < 3, (clip, q.get("id")))
    images = [{"type": "image", "image": f"frames/{clip}/f{i:02d}.jpg"} for i in frames]
    row = {"messages": [{"role": "user", "content": images + [{"type": "text", "text": prompt_text(q)}]},
                        {"role": "assistant", "content": LETTERS[q["answer_id"]]}]}
    if with_meta:   # for scoring only; evaluation files are never uploaded
        row["_meta"] = {"id": f"{split}/{clip}/q{q['id']}", "clip": clip, "answer": LETTERS[q["answer_id"]],
                        "options": q["options"], "area": q["area"]}
    return row


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(".jsonl.part")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


# ------------------------------------------------------------------ frames ---------------------------------------
def extract_frames(video: str, out_dir: str, n: int = FRAMES_EXTRACTED, long_side: int = LONG_SIDE,
                   quality: int = JPEG_QUALITY) -> str:
    """n frames at the centres of n equal time segments (decoded with PyAV, i.e. FFmpeg), long side scaled down to
    long_side, saved as f00.jpg ... Written to a temp folder that is renamed when all n exist."""
    import av
    from PIL import Image

    video, out_dir = Path(video), Path(out_dir)
    tmp = out_dir.with_name("." + out_dir.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        tb, t0 = float(stream.time_base), stream.start_time or 0
        if stream.duration:
            dur = float(stream.duration * stream.time_base)
        elif container.duration:
            dur = container.duration / 1e6
        else:
            raise RuntimeError(f"{video.name}: no duration in the file; re-encode it (e.g. with ffmpeg)")
        targets = [(i + 0.5) * dur / n for i in range(n)]
        got, last = [], None
        for frame in container.decode(stream):
            t = (frame.pts - t0) * tb if frame.pts is not None else None
            last = frame
            while len(got) < n and t is not None and t >= targets[len(got)]:
                got.append(frame.to_image())
            if len(got) == n:
                break
        fills = 0
        while len(got) < n and last is not None:      # the very end of a clip whose stated duration is a bit long
            got.append(last.to_image())
            fills += 1
    if fills > 1:
        raise RuntimeError(f"{video.name}: {fills} of {n} frames had to repeat the last frame (duration problem)")
    check(len(got) == n, f"{video.name}: only {len(got)} frames decoded")
    for i, img in enumerate(got):
        img = img.convert("RGB")
        scale = long_side / max(img.size)
        if scale < 1:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
        img.save(tmp / f"f{i:02d}.jpg", "JPEG", quality=quality)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    return video.stem


# ------------------------------------------------------------------ remote zip members (HTTP range) ---------------
class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file through HTTP Range requests (GET only, no auth)."""

    def __init__(self, url: str, timeout: float = 120):
        self.url, self.timeout, self.pos = url, timeout, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=timeout) as r:
            self.size = int(r.headers["Content-Length"])
            check(r.headers.get("Accept-Ranges", "") == "bytes", "server does not take Range requests")

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or len(b) == 0:
            return 0
        data = _range_get(self.url, self.pos, min(self.pos + len(b), self.size) - 1)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def _range_get(url: str, first: int, last: int, tries: int = 5) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(req, timeout=300) as r:
                check(r.status == 206, f"expected 206 Partial Content, got {r.status}")
                data = r.read()
            check(len(data) == last - first + 1, "short range read")
            return data
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def bounded(dec, chunk: bytes, step: int = 4 << 20):
    """Decompress `chunk` in pieces of at most `step` bytes, so a crafted archive cannot blow up memory."""
    if dec is None:
        yield chunk
        return
    if isinstance(dec, bz2.BZ2Decompressor):
        yield dec.decompress(chunk, max_length=step)
        while not dec.needs_input and not dec.eof:
            yield dec.decompress(b"", max_length=step)
    else:                                            # zlib.decompressobj
        yield dec.decompress(chunk, step)
        while dec.unconsumed_tail:
            yield dec.decompress(dec.unconsumed_tail, step)


def fetch_clips(split: str, clips: list[str], dest: Path, threads: int = 8) -> None:
    """Copy the chosen clips out of the split's zip to dest/<clip>.mp4, without downloading the whole zip."""
    url = BUCKET + VIDEO_ZIPS[split]
    zf = zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=8 * 1024 * 1024))
    members = {Path(i.filename).name.removesuffix(".mp4"): i for i in zf.infolist() if i.filename.endswith(".mp4")}
    missing = [c for c in clips if c not in members]
    check(not missing, f"{split}: not in {VIDEO_ZIPS[split]}: {missing[:5]}")

    def fetch_once(clip: str) -> None:
        """One ranged GET of the member's data, decompressed while streaming to disk, then size + CRC-32 checked."""
        info = members[clip]
        check(info.file_size <= MAX_VIDEO_BYTES, f"{clip} is {info.file_size} bytes")
        head = _range_get(url, info.header_offset, info.header_offset + 29)
        check(head[:4] == b"PK\x03\x04", f"{clip}: bad local header")
        start = info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
        make = {zipfile.ZIP_STORED: None, zipfile.ZIP_DEFLATED: lambda: zlib.decompressobj(-15),
                zipfile.ZIP_BZIP2: bz2.BZ2Decompressor}[info.compress_type]
        dec = make() if make else None
        if info.compress_size == 0:                    # empty member: nothing to fetch
            check(info.file_size == 0, f"{clip}: empty data")
            (dest / f"{clip}.mp4").write_bytes(b"")
            return
        tmp, crc, size = dest / f".{clip}.mp4.part", 0, 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + info.compress_size - 1}"})
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
            check(r.status == 206, f"expected 206 Partial Content, got {r.status}")
            while chunk := r.read(1 << 20):
                for part in bounded(dec, chunk):
                    crc, size = zlib.crc32(part, crc), size + len(part)
                    if size > info.file_size:
                        raise ValueError(f"{clip}: longer than its stated size")
                    f.write(part)
        check(size == info.file_size and crc == info.CRC, f"{clip}: size/CRC mismatch")
        tmp.rename(dest / f"{clip}.mp4")    # our own file name: zip paths are never used as paths

    def fetch(clip: str) -> None:
        for attempt in range(3):
            try:
                return fetch_once(clip)
            except Exception:
                (dest / f".{clip}.mp4.part").unlink(missing_ok=True)
                if attempt == 2:
                    raise
                time.sleep(5 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=threads) as pool:
        for k, fut in enumerate(as_completed([pool.submit(fetch, c) for c in clips]), 1):
            fut.result()
            if k % 50 == 0 or k == len(clips):
                print(f"[{split}] fetched {k}/{len(clips)} clips", flush=True)


# ------------------------------------------------------------------ main -----------------------------------------
def build(out: Path, frame_counts: list[int], train_clips: list[int | None], videos_dir: Path | None,
          workers: int, chunk: int, n_test: int = N_TEST, n_dev: int = N_DEV) -> dict:
    ann = load_annotations(out / "annotations")
    splits = split_clips(ann, n_test, n_dev)
    frames_dir, tmp_videos = out / "frames", out / "videos_tmp"
    frames_dir.mkdir(parents=True, exist_ok=True)
    done = lambda c: all((frames_dir / c / f"f{i:02d}.jpg").exists() for i in range(FRAMES_EXTRACTED))
    local = {}
    if videos_dir:
        local = {p.stem: p for p in Path(videos_dir).expanduser().rglob("*.mp4") if VIDEO_ID.match(p.stem)}

    for split, clips in (("train", splits["train"]), ("valid", splits["test"] + splits["dev"])):
        todo = [c for c in clips if not done(c)]
        print(f"[{split}] {len(clips) - len(todo)} clips already have frames, {len(todo)} to do", flush=True)
        for c0 in range(0, len(todo), chunk):          # fetch -> frames -> delete, a chunk at a time (bounded disk)
            part = todo[c0:c0 + chunk]
            if videos_dir:
                missing = [c for c in part if c not in local]
                check(not missing, f"not in --videos-dir: {missing[:5]}")
                paths = {c: local[c] for c in part}
            else:
                tmp_videos.mkdir(exist_ok=True)
                fetch_clips(split, [c for c in part if not (tmp_videos / f"{c}.mp4").exists()], tmp_videos)
                paths = {c: tmp_videos / f"{c}.mp4" for c in part}
            with ProcessPoolExecutor(max_workers=workers) as pool:
                for fut in as_completed([pool.submit(extract_frames, str(p), str(frames_dir / c))
                                         for c, p in paths.items()]):
                    fut.result()
            if not videos_dir:
                for p in paths.values():
                    p.unlink(missing_ok=True)
            print(f"[{split}] frames for {min(c0 + chunk, len(todo))}/{len(todo)} clips", flush=True)
    shutil.rmtree(tmp_videos, ignore_errors=True)

    stats = {"seed": SEED, "frames_extracted": FRAMES_EXTRACTED, "long_side": LONG_SIDE, "jpeg_quality": JPEG_QUALITY}
    questions = lambda split, clips: [(c, q) for c in clips for q in ann[split][c]["mc_question"]]
    eval_q = {"test": questions("valid", sorted(splits["test"])), "dev": questions("valid", sorted(splits["dev"]))}
    for k in frame_counts:
        keep = FRAME_SUBSETS[k]
        for n in train_clips:
            check(n is None or 0 < n <= len(splits["train"]), f"--train-clips {n}: the train split has {len(splits['train'])} clips")
            clips = splits["train"] if n is None else splits["train"][:n]      # nested prefixes of the seeded order
            rows = [make_sample(c, q, keep, "train", False) for c, q in questions("train", clips)]
            name = f"train_{k}f.jsonl" if n is None else f"train_{n}c_{k}f.jsonl"
            write_jsonl(out / name, rows)
            stats[name] = {"clips": len(clips), "samples": len(rows)}
        for split, qs in eval_q.items():
            rows = [make_sample(c, q, keep, "valid", True) for c, q in qs]
            write_jsonl(out / f"{split}_{k}f.jsonl", rows)
            stats[f"{split}_{k}f.jsonl"] = {"clips": len({c for c, _ in qs}), "samples": len(rows)}
    stats["matches_reported_files"] = {k: hashlib.sha256((out / k).read_bytes()).hexdigest() == v
                                       for k, v in EXPECTED_SHA256.items() if (out / k).exists()}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def local_check(path: Path) -> None:
    """NexCloud's own format check, run locally (no key, no network), if the SDK is installed."""
    try:
        from nextron_cloud.data import check_file
    except ImportError:
        print("nextron-cloud not installed: skipping the local format check")
        return
    r = check_file(path)
    print(f"check {path.name}: ok={r.ok} samples={r.samples} image parts={r.images}" +
          (f" errors={r.errors[:3]}" if r.errors else ""))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="recipes/multimodal_videoqa/data", help="output folder")
    ap.add_argument("--frames", default="16", help="comma list from 4, 8, 16 (frames per sample; NexCloud allows 16)")
    ap.add_argument("--train-clips", default="all", help="comma list of training clip counts, e.g. 300,1000,all")
    ap.add_argument("--videos-dir", help="folder with <clip id>.mp4 files you downloaded; default: range-read the zips")
    ap.add_argument("--workers", type=int, default=6, help="processes for frame extraction")
    ap.add_argument("--chunk", type=int, default=100, help="clips fetched and framed per round (bounds disk use)")
    ap.add_argument("--n-test", type=int, default=N_TEST, help="test clips from the valid split (ours: 1,000)")
    ap.add_argument("--n-dev", type=int, default=N_DEV, help="dev clips from the valid split (ours: 300)")
    a = ap.parse_args()
    frame_counts = sorted({int(x) for x in a.frames.split(",")})
    check(set(frame_counts) <= set(FRAME_SUBSETS), f"--frames must be from {sorted(FRAME_SUBSETS)}")
    train_clips = [None if x == "all" else int(x) for x in a.train_clips.split(",")]
    out = Path(a.out)
    if not all((out / "annotations" / f"mc_question_{s}.json").exists() for s in ANNOTATION_ZIPS):
        download_annotations(out / "annotations")
    stats = build(out, frame_counts, train_clips, Path(a.videos_dir) if a.videos_dir else None, a.workers, a.chunk,
                  a.n_test, a.n_dev)
    print(json.dumps(stats, indent=1))
    for name in stats:
        if name.startswith("train_"):
            local_check(out / name)


if __name__ == "__main__":
    main()
