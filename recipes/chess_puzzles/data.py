"""Build the chess-puzzle data from the Lichess puzzle database: training, validation, dev and test JSONL files.

Free and local: no NexCloud call. The only network use is the download of the Lichess puzzle database (3 parquet
files from Hugging Face at a pinned revision) and of ChessBench's puzzle file, each kept only if its sha256 matches.

What it does
1. Reads every puzzle (6,157,341). The published FEN is the position before the opponent's move and the published
   moves start with that move; the prompt shows the position after it, the side to play and the move itself, and the
   answer is the rest of the line in UCI (for example "e8e2 h2h1 c3c1").
2. Splits by source game, so no game feeds both training and evaluation: a game goes to test, dev or validation by a
   hash of its id (0.4%, 0.3%, 0.3% of games), every other game to training. Training drops every puzzle whose
   position (piece placement and side to move) occurs in an evaluation pool; dev and validation drop positions of
   the test pool, validation also those of dev. Fixed samples in a hashed order, one puzzle per position:
   test 10,000, dev 3,000, validation 2,000.
3. ChessBench test: ChessBench's 10,000 Lichess puzzles minus every puzzle whose id or position is in the 1M
   training file, test, dev or validation (8,357 remain).
4. Training files, all in a hashed order:
   sft_train_curated.jsonl   3,815,766 puzzles: the 1M file plus every unused puzzle rated 1400 or more and a seeded
                             10% of those rated below 1400; then any puzzle that shares an id, a position (before or
                             after the opponent's move) or a source game with an evaluation set is removed, and one
                             puzzle per position is kept.
   sft_train_1m.jsonl        the first 1,000,000 training puzzles; sft_train_100k.jsonl its first 100,000.
   sft_train_1m_clean.jsonl  the 1M file with the same removal rule as the curated file (999,985 puzzles).

Output (in --out):
  sft_train_curated.jsonl, sft_val_2k.jsonl    upload these (train.py does)
  sft_train_100k.jsonl, sft_train_1m.jsonl, sft_train_1m_clean.jsonl    for the learning-rate sweep and ablations
  dev_eval.jsonl, test.jsonl, chessbench_test.jsonl    evaluation files (id, messages, fen, gold, rating, themes);
                                                       never upload
  stats.json                                   counts and the sha256 of every file
The 0.85 GB download is kept in raw/. Time: the download, then about 10 minutes.

Run from the repository root (--out defaults to recipes/chess_puzzles/data):
  python recipes/chess_puzzles/data.py
With the pinned packages every file is byte-identical to the one behind README.md; stats.json says whether it matches.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import sys
import urllib.request
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.pgn

REPO = "Lichess/chess-puzzles"
REVISION = "461725966ea46898ec6481372a6326de3281bfbd"
SHARDS = {
    "train-00000-of-00003.parquet": "5352e3bff4d6163851c07a0cc922b1ff72875cc6f75d994bdfc3272a37ca9e87",
    "train-00001-of-00003.parquet": "e14fbdbe36691a075d3ee37673111d03d208c17d536b9d52142a8a7e1d7c0715",
    "train-00002-of-00003.parquet": "9fa25137dae8918eeb132c4bb0aaff01b3c5525e6a45f6c06b01fd00a77f10f1",
}
CHESSBENCH_URL = "https://storage.googleapis.com/searchless_chess/data/puzzles.csv"
CHESSBENCH_SHA = "099d54e681a07b9e82b4462aaf5436a6e833edc6f56b92ea7c2d2413f7efbe48"
COLS = ["PuzzleId", "GameId", "FEN", "Moves", "Rating", "RatingDeviation", "Popularity", "NbPlays", "Themes"]
N_TEST, N_DEV, N_VAL, N_1M, N_100K = 10_000, 3_000, 2_000, 1_000_000, 100_000
SEED, RATING_CUT, LOW_FRAC = 20261216, 1400, 0.10

PROMPT_HEAD = "Solve this chess puzzle."
PROMPT_TAIL = ("Give the full solution line in UCI notation (for example e2e4): your moves and the opponent's forced "
               "replies, in order, separated by spaces, starting with your move. Reply with the moves only.")

# sha256 of the files behind README.md
EXPECTED = {
    "sft_train_curated.jsonl": "671ae2619337a86459c890be0aae04e8bd91d591dab6e89b52a6ae749f101bb5",
    "sft_train_1m.jsonl": "f365d38abee01602190e5776450a3a0cf06755f07829162a5807f9f0fd40233e",
    "sft_train_100k.jsonl": "e047f26cfbf83b3f580d4c2dfbd6ad481e4b38043aa9d88cbe0f87daae443263",
    "sft_train_1m_clean.jsonl": "5e0ccdb4190becbd747d22db4e4efc6fae6584c5670a6203cc1ee71e4c52a753",
    "sft_val_2k.jsonl": "1e8e875a6d516d3032b47cdd69950ee95deac90d9b1b51b0149d1b86d2a1810c",
    "dev_eval.jsonl": "99014d0c450a2690a56c840597d5b707ddd443b80152665653ff958f527e4069",
    "test.jsonl": "66f816a542d5283910d92111adafe7448875dc50a804fc6ab5f9dda96d611d0c",
    "chessbench_test.jsonl": "de4d1b4d4b8b89e1e343a0b023ff43f9ea357acc47ffa78080566db32dbba1a2",
}


# ---------------------------------------------------------------- puzzle text and keys
def presented_position(fen: str, moves: str) -> tuple[chess.Board, str, list[str]]:
    """(board after the opponent's move, that move, solution moves). ValueError on any illegal move."""
    board = chess.Board(fen)
    toks = moves.split()
    if len(toks) < 2:
        raise ValueError("fewer than 2 moves")
    check = board.copy()
    for t in toks:
        mv = chess.Move.from_uci(t)
        if mv not in check.legal_moves:
            raise ValueError(f"illegal move {t}")
        check.push(mv)
    board.push(chess.Move.from_uci(toks[0]))
    return board, toks[0], toks[1:]


def prompt(fen: str, opp: str) -> str:
    board = chess.Board(fen)
    side = "White" if board.turn == chess.WHITE else "Black"
    return "\n".join([PROMPT_HEAD, f"Position (FEN): {board.fen()}", f"You play: {side}",
                      f"Opponent's last move (UCI): {opp}", PROMPT_TAIL])


def position_key(board: chess.Board) -> str:
    """Piece placement and side to move (castling, en passant and clocks ignored)."""
    return board.board_fen() + (" w" if board.turn == chess.WHITE else " b")


def game_key(game_id: str) -> str:
    """'71ygsFeE/black#38' -> '71ygsFeE'."""
    return game_id.split("/")[0].split("#")[0]


def u01(tag: str, key: str) -> float:
    return int.from_bytes(hashlib.sha256(f"{tag}:{key}".encode()).digest()[:8], "big") / 2**64


def order_key(pid: str) -> str:
    return hashlib.sha256(f"chess-order-v1:{pid}".encode()).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- download
def fetch(url: str, dest: Path, sha: str) -> Path:
    if not (dest.exists() and sha256_file(dest) == sha):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        print(f"downloading {url}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as r, tmp.open("wb") as f:
            while chunk := r.read(1 << 22):
                f.write(chunk)
        tmp.replace(dest)
    got = sha256_file(dest)
    if got != sha:
        raise SystemExit(f"sha256 mismatch for {dest.name}: {got} (expected {sha})")
    return dest


# ---------------------------------------------------------------- parsing
def process(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        try:
            board, opp, gold = presented_position(r["FEN"], r["Moves"])
        except ValueError:
            continue
        if len(gold) % 2 == 0:
            continue
        game = game_key(r["GameId"])
        u = u01("chess-split-v1", game)
        split = "test" if u < 0.004 else "dev" if u < 0.007 else "val" if u < 0.010 else "train"
        out.append({"id": r["PuzzleId"], "game": game, "split": split, "fen": board.fen(), "opp": opp,
                    "gold": " ".join(gold), "pos": position_key(board),
                    "pre": position_key(chess.Board(r["FEN"])), "rating": int(r["Rating"]),
                    "themes": list(r["Themes"] or [])})
    return out


def chessbench(path: Path) -> list[dict]:
    keep = []
    for r in csv.DictReader(open(path, encoding="utf-8", newline="")):
        board, opp, gold = presented_position(r["FEN"], r["Moves"])
        game = chess.pgn.read_game(io.StringIO(r["PGN"]))
        f = r["FEN"].split()
        if game is None or position_key(game.end().board()) != f"{f[0]} {f[1]}":
            raise SystemExit(f"ChessBench row {r['PuzzleId']}: PGN end position differs from FEN")
        keep.append({"id": r["PuzzleId"], "fen": board.fen(), "opp": opp, "gold": " ".join(gold),
                     "rating": int(r["Rating"]), "themes": [], "pos": position_key(board)})
    return keep


def take(pool: list[dict], n: int) -> list[dict]:
    """The first n puzzles in hashed order, one per position."""
    out, seen = [], set()
    for r in sorted(pool, key=lambda r: order_key(r["id"])):
        if r["pos"] not in seen:
            seen.add(r["pos"])
            out.append(r)
            if len(out) == n:
                break
    return out


def remove_overlaps(rows: list[dict], keys: dict) -> list[dict]:
    return [r for r in rows if not (r["id"] in keys["id"] or r["pos"] in keys["pos"] or r["pre"] in keys["pos"]
                                     or r["game"] in keys["game"])]


# ---------------------------------------------------------------- output
def write(path: Path, rows) -> int:
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def sft(r: dict) -> dict:
    return {"messages": [{"role": "user", "content": prompt(r["fen"], r["opp"])},
                         {"role": "assistant", "content": r["gold"]}]}


def evaluation(r: dict) -> dict:
    return {"id": r["id"], "messages": [{"role": "user", "content": prompt(r["fen"], r["opp"])}],
            "fen": r["fen"], "gold": r["gold"], "rating": r["rating"], "themes": r["themes"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="recipes/chess_puzzles/data", help="output folder")
    ap.add_argument("--workers", type=int, default=8, help="processes parsing the puzzles")
    a = ap.parse_args()
    import pyarrow.parquet as pq

    out = Path(a.out)
    raw = out / "raw"
    for name, sha in SHARDS.items():
        fetch(f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/{name}", raw / name, sha)
    fetch(CHESSBENCH_URL, raw / "chessbench_puzzles.csv", CHESSBENCH_SHA)

    batches = [b.to_pylist() for name in SHARDS
               for b in pq.ParquetFile(raw / name).iter_batches(batch_size=20_000, columns=COLS)]
    n_raw = sum(map(len, batches))
    recs = []
    gc.freeze()
    with Pool(a.workers) as pool:
        for o in pool.imap(process, batches, chunksize=1):
            recs.extend(o)
    del batches
    print(f"puzzles {n_raw:,}, usable {len(recs):,}", flush=True)
    by_id = {r["id"]: r for r in recs}
    assert len(by_id) == len(recs), "duplicate PuzzleId"

    # 1-2. splits by source game, de-duplicated by position
    pools = {s: [r for r in recs if r["split"] == s] for s in ("test", "dev", "val", "train")}
    pos = {s: {r["pos"] for r in pools[s]} for s in ("test", "dev", "val")}
    dev_pool = [r for r in pools["dev"] if r["pos"] not in pos["test"]]
    test_dev = pos["test"] | pos["dev"]
    eval_pos = test_dev | pos["val"]
    val_pool = [r for r in pools["val"] if r["pos"] not in test_dev]
    train_pool = [r for r in pools["train"] if r["pos"] not in eval_pos]
    test, dev, val = take(pools["test"], N_TEST), take(dev_pool, N_DEV), take(val_pool, N_VAL)
    train_sorted = sorted(train_pool, key=lambda r: order_key(r["id"]))
    t1m = train_sorted[:N_1M]

    # 3. ChessBench minus the 1M training file and evaluation sets
    ours_id = {r["id"] for s in (t1m, test, dev, val) for r in s}
    ours_pos = {r["pos"] for s in (t1m, test, dev, val) for r in s}
    cb_all = chessbench(raw / "chessbench_puzzles.csv")
    cb = [k for k in cb_all if k["id"] not in ours_id and k["pos"] not in ours_pos]

    # 4. the removal rule: id, position (presented or before the opponent's move) or source game of any eval set
    keys = {"id": set(), "pos": set(), "game": set()}
    for s in (test, dev, val, cb):
        for m in s:
            keys["id"].add(m["id"])
            keys["pos"].add(m["pos"])
            d = by_id.get(m["id"])
            if d is not None:
                keys["pos"].add(d["pre"])
                keys["game"].add(d["game"])
    t1m_clean = remove_overlaps(t1m, keys)
    t1m_ids = {r["id"] for r in t1m}
    unused = [r for r in train_pool if r["id"] not in t1m_ids]
    hi = [r for r in unused if r["rating"] >= RATING_CUT]
    lo = [r for r in unused if r["rating"] < RATING_CUT and u01(f"chess-curated-v1:{SEED}", r["id"]) < LOW_FRAC]
    kept = t1m_clean + sorted(remove_overlaps(hi + lo, keys), key=lambda r: order_key(r["id"]))
    seen, curated = set(), []
    for r in kept:   # the 1M file's puzzles first, then the added ones, each in hashed order
        if r["pos"] not in seen:
            seen.add(r["pos"])
            curated.append(r)
    curated.sort(key=lambda r: order_key(r["id"]))

    files = {
        "sft_train_curated.jsonl": (sft, curated), "sft_train_1m.jsonl": (sft, t1m),
        "sft_train_100k.jsonl": (sft, t1m[:N_100K]), "sft_train_1m_clean.jsonl": (sft, t1m_clean),
        "sft_val_2k.jsonl": (sft, val), "dev_eval.jsonl": (evaluation, dev), "test.jsonl": (evaluation, test),
        "chessbench_test.jsonl": (evaluation, cb),
    }
    stats = {"source": f"{REPO} @ {REVISION}", "puzzles": n_raw, "usable": len(recs),
             "chessbench_source_rows": len(cb_all), "files": {}}
    for name, (fmt, rows) in files.items():
        p = out / name
        n = write(p, (fmt(r) for r in rows))
        sha = sha256_file(p)
        exp = EXPECTED[name]
        stats["files"][name] = {"rows": n, "sha256": sha, "matches_reference": None if exp is None else sha == exp}
        print(f"wrote {p} ({n:,} rows){'' if exp is None else ' matches' if sha == exp else ' DIFFERS'}", flush=True)
    stats["curated_rating"] = dict(sorted(Counter(min(r["rating"] // 400 * 400, 2400) for r in curated).items()))
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    bad = [k for k, v in stats["files"].items() if v["matches_reference"] is False]
    if bad:
        sys.exit(f"files differ from the reference build: {', '.join(bad)}")


if __name__ == "__main__":
    main()
