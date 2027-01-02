"""Serve a model on NexCloud, ask every chess puzzle of an evaluation file, score the replies; always stop the run.

  run      PAID with --yes: start an inference run of --job (a fine-tuned model) or --base (the untrained model,
           served directly), send every puzzle of --set not yet in --out (250 prompts per call), stop the run (also
           on Ctrl-C or an error), then print NexCloud's bill for the run (jobs.billing) and save it as
           <out stem>.billing.json next to the replies. Without --yes it prints the run's price. Re-running the same
           command asks only the missing puzzles.
  score    Free: full-line and first-move accuracy, and the legal first-move rate, for each replies file; by theme
           with --by-theme.
  compare  Free: paired difference A - B (full line and first move): 95% CI from a paired bootstrap over puzzles
           (10,000 resamples, seed 0) and an exact two-sided McNemar test.
  --stop-at-mate (score, compare; standard prompt): the reply must also stop at the mate: a full line that ends in
           checkmate counts as wrong if the answer writes more moves after the mating move. First move is unchanged.
  --prompt matched (run, score, compare): the zero-shot prompt used to compare with other models: the same position
           lines, then "Give the full solution in space-separated UCI ... Return either the move sequence alone or a
           JSON object with only a "moves" string. Do not include an explanation."; thinking off for the Qwen models
           (Claude Opus 5.5 and GPT-6 Sol ran with thinking set to low), max_tokens 8,192; strict scoring (the
           reply must be only UCI moves, alone or as {"moves": "..."}; a reply cut off at the limit or with any other
           text scores as wrong).

How a puzzle is sent: greedy (temperature 0), one reply.
  fine-tuned model  the user turn exactly as stored in the evaluation file; max_tokens 1,024.
  untrained model   three solved training puzzles first (the first ones in sft_train_1m.jsonl whose solutions have 1,
                    3 and 5 moves), as earlier user and assistant turns, then the puzzle; thinking off (rendered with
                    the model's own chat template, so it needs the Qwen4 tokenizer, see --tokenizer); max_tokens 4,096.

Scoring (the same rule for every model): the answer is the last line or code block of the reply whose first move is
legal in the position, preferring lines made mostly of moves; moves may be UCI (e2e4), long algebraic or SAN, and are
read up to the first illegal move or checkmate. Full line: every move equals the Lichess solution, except that at any
of the player's moves a different legal move that gives checkmate is accepted and must end the line. First move: the
first move equals the solution's or gives checkmate.

From the repository root, with R=recipes/chess_puzzles:
  python $R/evaluate.py run --job job_... --set test --out $R/results/full_test.jsonl --yes
  python $R/evaluate.py run --base --set test --out $R/results/base_test.jsonl --yes
  python $R/evaluate.py score $R/results/full_test.jsonl $R/results/base_test.jsonl
  python $R/evaluate.py compare $R/results/full_test.jsonl $R/results/base_test.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import signal
import time
import uuid
from math import comb
from pathlib import Path

import chess

MODEL = "qwen4-35b-a3b"
DATA = "recipes/chess_puzzles/data"
SETS = {"test": "test.jsonl", "dev": "dev_eval.jsonl", "chessbench": "chessbench_test.jsonl"}
CHUNK, SAMPLE_TIMEOUT = 250, 2 * 3600
MAX_TOKENS = {"fine-tuned": 1024, "untrained": 4096, "matched": 8192}
TAIL = ("Give the full solution line in UCI notation (for example e2e4): your moves and the opponent's forced "
        "replies, in order, separated by spaces, starting with your move. Reply with the moves only.")
MATCHED_TAIL = ("Give the full solution in space-separated UCI, including promotion suffixes. Start with your move, "
                "then alternate with the opponent's best replies. Return either the move sequence alone or "
                'a JSON object with only a "moves" string. Do not include an explanation.')
THEMES = ("Mate in One", "Mating Sequences", "Opening Tactics", "Middlegame Tactics", "Endgame Tactics")
SHOT_PLIES = (1, 3, 5)
THINKING_OFF = ("Reasoning effort is set to off.", "<think></think>")   # what Qwen4's template renders for "off"
TOKENIZER = ("Qwen/Qwen4-35B-A3B", "tokenizer-compat", "c93e56b88723044caa5fb44d752795e41f7a0cc8")  # repo, folder, revision


# ---------------------------------------------------------------- reading the answer
_THINK = re.compile(r"<think>.*?</think>", re.S)
_SAN = re.compile(r"^(?:O-O(?:-O)?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|[a-h](?:x[a-h])?[1-8](?:=?[QRBNqrbn])?)[+#]?$")
_UCI = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
_LONG = re.compile(r"^([KQRBN])?([a-h][1-8])[-x]?([a-h][1-8])=?([QRBNqrbn])?$")
_MOVE_NO = re.compile(r"^\d+\.+(?:\.\.)?")
_NUM_LINE = re.compile(r"^\s*[*_`]*\d+\.")
_FENCE = re.compile(r"```[a-zA-Z]*\n?(.*?)```", re.S)
_PAREN = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
_LABEL = re.compile(r"^\s*[*_`]*[A-Za-z][A-Za-z ]{0,38}:\s*")
_LIST = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+")
_PIECE = {"K": chess.KING, "Q": chess.QUEEN, "R": chess.ROOK, "B": chess.BISHOP, "N": chess.KNIGHT}


def _clean(tok: str) -> str:
    tok = tok.strip().strip("*`_()[]{}\"'“”,;:").replace("…", "...")
    tok = re.sub(r"^\.+", "", _MOVE_NO.sub("", tok))
    tok = tok.replace("e.p.", "").rstrip("!?.,;:")
    return tok.replace("0-0-0", "O-O-O").replace("0-0", "O-O")


def _move_like(tok: str) -> bool:
    bare = tok.rstrip("+#")
    return bool(_UCI.match(bare.lower()) or _LONG.match(bare) or _SAN.match(tok))


def _parse(board: chess.Board, tok: str):
    """The legal move a move-like token names in this position, else None."""
    bare = tok.rstrip("+#")
    m = _LONG.match(bare)
    if _UCI.match(bare.lower()) or (m and (m.group(1) or "-" in bare or "x" in bare or "=" in bare)):
        if m:
            piece, a, b, promo = m.groups()
        else:
            piece, a, b, promo = None, bare[:2].lower(), bare[2:4].lower(), (bare[4:] or None)
        try:
            mv = chess.Move.from_uci(a + b + (promo.lower() if promo else ""))
        except ValueError:
            return None
        if mv not in board.legal_moves or (piece and board.piece_type_at(mv.from_square) != _PIECE[piece]):
            return None
        if "x" in bare and not board.is_capture(mv):
            return None
        return mv
    if _SAN.match(tok):
        try:
            mv = board.parse_san(tok)
        except ValueError:
            return None
        return None if "x" in tok and not board.is_capture(mv) else mv
    return None


def _tokens(text: str) -> list[str]:
    return [t for t in (_clean(r) for r in _PAREN.sub(" ", text).split()) if t and _move_like(t)]


def _line_candidates(text: str) -> list[str]:
    out, run = [], []
    for line in [x for x in text.splitlines() if x.strip()]:
        if _NUM_LINE.match(line):      # "1. e4 e5" lines in a row form one candidate
            run.append(line)
            continue
        if run:
            out.append(" ".join(run))
            run = []
        out.append(line)
    if run:
        out.append(" ".join(run))
    return out


def _candidates(text: str) -> list[str]:
    out, pos = [], 0
    for f in _FENCE.finditer(text):
        out += _line_candidates(text[pos:f.start()])
        out.append(f.group(1))
        pos = f.end()
    return out + _line_candidates(text[pos:])


def _move_share(candidate: str) -> float:
    text = _LABEL.sub("", _LIST.sub("", _PAREN.sub(" ", candidate)))
    words = [t for t in (_clean(r) for r in text.split()) if t]
    return sum(_move_like(t) for t in words) / len(words) if words else 0.0


def _answer_text(reply: str, fen: str) -> str:
    text = reply or ""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif "<think>" in text:
        return ""
    text = _THINK.sub(" ", text)
    board = chess.Board(fen)
    with_moves = [c for c in _candidates(text) if _tokens(c)]
    for c in reversed(with_moves):
        if _move_share(c) >= 0.5 and _parse(board, _tokens(c)[0]) is not None:
            return c
    for c in reversed(with_moves):
        if _parse(board, _tokens(c)[0]) is not None:
            return c
    return with_moves[-1] if with_moves else ""


def extract_line(reply: str, fen: str) -> list[str]:
    """UCI moves of the answer, up to the first illegal move (marked "illegal") or checkmate."""
    board, out = chess.Board(fen), []
    for tok in _tokens(_answer_text(reply, fen)):
        mv = _parse(board, tok)
        if mv is None:
            out.append("illegal")
            break
        out.append(mv.uci())
        board.push(mv)
        if board.is_checkmate():
            break
    return out


def moves_after_mate(reply: str, fen: str) -> bool:
    """True if the answer read by extract_line reaches checkmate and still has move tokens after the mating move."""
    board, toks = chess.Board(fen), _tokens(_answer_text(reply, fen))
    for i, tok in enumerate(toks):
        mv = _parse(board, tok)
        if mv is None:
            return False
        board.push(mv)
        if board.is_checkmate():
            return i + 1 < len(toks)
    return False


def _mates(board: chess.Board, uci: str) -> bool:
    try:
        mv = chess.Move.from_uci(uci)
    except ValueError:
        return False
    if mv not in board.legal_moves:
        return False
    b = board.copy()
    b.push(mv)
    return b.is_checkmate()


def score_one(fen: str, gold: list[str], pred: list[str]) -> dict[str, bool]:
    board = chess.Board(fen)
    first = bool(pred) and (pred[0] == gold[0] or _mates(board, pred[0]))
    line = False
    for i, g in enumerate(gold):
        if i >= len(pred):
            break
        if i % 2 == 0 and pred[i] != g and _mates(board, pred[i]):
            line = len(pred) == i + 1
            break
        if pred[i] != g:
            break
        board.push(chess.Move.from_uci(g))
    else:
        line = len(pred) == len(gold)
    return {"full_line": line, "first_move": first, "legal_first": bool(pred) and pred[0] != "illegal"}


def strict_line(reply: str) -> list[str]:
    """--prompt matched: the reply (after any thinking) must be only UCI moves, alone, as {"moves": "..."} or in one
    code fence; anything else gives no answer."""
    text = (reply or "").rsplit("</think>", 1)[-1].strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    if m:
        text = m.group(1).strip()
    if text.startswith("{"):
        try:
            obj = json.loads(text)
        except ValueError:
            return []
        if not (isinstance(obj, dict) and set(obj) == {"moves"} and isinstance(obj["moves"], str)):
            return []
        text = obj["moves"]
    words = text.split()
    if not words or not all(_UCI.match(w) for w in words):
        return []
    return words


def strict_score(fen: str, gold: list[str], pred: list[str]) -> dict[str, bool]:
    """As score_one, but every move of the reply must be legal for a full line."""
    board, legal = chess.Board(fen), 0
    for w in pred:
        try:
            mv = chess.Move.from_uci(w)
        except ValueError:
            break
        if mv not in board.legal_moves:
            break
        board.push(mv)
        legal += 1
    s = score_one(fen, gold, pred if legal == len(pred) else pred[:legal] + ["illegal"])
    return s | {"first_move": legal >= 1 and s["first_move"]}


def theme(row: dict) -> str:
    """Theme group of a Lichess puzzle: mates by length, other tactics by game phase."""
    th = row["themes"]
    if any(t == "mate" or t.startswith("mateIn") for t in th):
        return "Mate in One" if len(row["gold"].split()) == 1 else "Mating Sequences"
    phase = [t for t in ("opening", "middlegame", "endgame") if t in th]
    if not phase:
        return "Other"
    return {"opening": "Opening Tactics", "middlegame": "Middlegame Tactics", "endgame": "Endgame Tactics"}[phase[0]]


# ---------------------------------------------------------------- files
def load_rows(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f]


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
    if lines and not lines[-1].endswith("\n") and len(out) == len(lines):
        with path.open("a", encoding="utf-8") as f:   # complete last line without a newline: end it before appending
            f.write("\n")
    return out


def scored(rows: list[dict], replies_path, matched: bool = False, stop_at_mate: bool = False) -> list[dict]:
    got = {r["id"]: r for r in load_rows(replies_path)}
    missing = [r["id"] for r in rows if r["id"] not in got]
    if missing:
        raise SystemExit(f"{replies_path}: {len(missing):,} puzzles have no reply (first: {missing[0]})")
    out = []
    for r in rows:
        g, gold = got[r["id"]], r["gold"].split()
        if matched:
            pred = strict_line(g["reply"]) if g.get("finish_reason") == "stop" else []
            out.append(strict_score(r["fen"], gold, pred) | {"id": r["id"]})
        else:
            s = score_one(r["fen"], gold, extract_line(g["reply"], r["fen"]))
            if stop_at_mate and s["full_line"] and moves_after_mate(g["reply"], r["fen"]):
                s["full_line"] = False
            out.append(s | {"id": r["id"]})
    return out


# ---------------------------------------------------------------- prompts
def shots(train_1m: Path) -> list[dict]:
    found = {}
    with train_1m.open(encoding="utf-8") as f:
        for x in f:
            m = json.loads(x)["messages"]
            n = len(m[1]["content"].split())
            if n in SHOT_PLIES and n not in found:
                found[n] = m
                if len(found) == len(SHOT_PLIES):
                    break
    return [turn for n in SHOT_PLIES for turn in found[n]]


def matched_messages(row: dict) -> list[dict]:
    text = row["messages"][0]["content"]
    if not text.endswith(TAIL):
        raise SystemExit(f"{row['id']}: unexpected prompt text")
    return [{"role": "user", "content": text.removesuffix(TAIL) + MATCHED_TAIL}]


def thinking_off(conversations: list[list[dict]], tokenizer: str) -> list[dict]:
    """Token prompts rendered with the model's own chat template, thinking off."""
    from transformers import AutoTokenizer
    if tokenizer:   # a local folder with the tokenizer files
        tok = AutoTokenizer.from_pretrained(tokenizer)
    else:
        repo, folder, revision = TOKENIZER
        tok = AutoTokenizer.from_pretrained(repo, subfolder=folder, revision=revision)
    out = []
    for msgs in conversations:
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if THINKING_OFF[0] not in text or not text.rstrip().endswith(THINKING_OFF[1]):
            raise SystemExit("the tokenizer's chat template does not render thinking off as expected")
        out.append({"tokens": tok(text, add_special_tokens=False)["input_ids"]})
    return out


# ---------------------------------------------------------------- inference
def sample(live, prompts, max_tokens, attempts=3):
    """Greedy replies for one chunk; a failed call is retried (10 s, 20 s), the last try in two halves."""
    kw = dict(n=1, max_tokens=max_tokens, temperature=0, timeout=SAMPLE_TIMEOUT)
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


def run(client, a) -> None:
    rows = load_rows(a.eval_file or Path(DATA) / SETS[a.set])
    out = Path(a.out)
    done = saved(out)
    if [d["id"] for d in done] != [r["id"] for r in rows[:len(done)]]:
        raise SystemExit(f"{out} holds replies to other puzzles; use another --out")
    print(f"{len(rows):,} puzzles, {len(done):,} already answered", flush=True)
    if len(done) >= len(rows):
        return
    who = dict(model=MODEL) if a.base else dict(job_id=a.job)
    quote = client.inference.estimate(max_hours=a.max_hours, **who)
    print(f"inference run of {a.job or MODEL}: holds ${(quote.credits or 0) / 100:.2f} for at most {a.max_hours} h; "
          f"token prices (cents per million) {quote.token_prices}")
    if not a.yes:
        print("price only (free). Add --yes to start the run.")
        return
    todo = rows[len(done):]
    if a.prompt == "matched":
        kind, prompts = "matched", thinking_off([matched_messages(r) for r in todo], a.tokenizer)
    elif a.base:
        pre = shots(Path(a.train_1m))
        kind, prompts = "untrained", thinking_off([pre + r["messages"] for r in todo], a.tokenizer)
    else:
        kind, prompts = "fine-tuned", [r["messages"] for r in todo]
    out.parent.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _interrupt)
    run_id, name = None, f"chess eval {out.stem} {uuid.uuid4().hex[:8]}"
    try:
        run_id = client.inference.start(max_hours=a.max_hours, idle_timeout=1800, name=name,
                                        tags=["chess_puzzles"], **who).id
        print(f"started {run_id}; loading the model", flush=True)
        client.inference.wait(run_id, timeout=3600)
        with client.inference.connect(run_id) as live, out.open("a", encoding="utf-8") as f:
            for start in range(0, len(todo), CHUNK):
                chunk = todo[start:start + CHUNK]
                batch = sample(live, prompts[start:start + CHUNK], MAX_TOKENS[kind])
                if len(batch) != len(chunk):
                    raise RuntimeError(f"got {len(batch)} replies for {len(chunk)} prompts")
                for r, group in zip(chunk, batch):
                    f.write(json.dumps({"id": r["id"], "reply": group[0].text or "",
                                        "finish_reason": group[0].finish_reason}, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  {len(done) + start + len(chunk):,}/{len(rows):,} answered", flush=True)
    except BaseException:
        print("interrupted or failed; replies so far are saved. Run the same command again to resume.", flush=True)
        raise
    finally:
        stop_run(client, run_id, name)
        if run_id:
            run_bill(client, run_id, out.with_suffix(".billing.json"))


def run_bill(client, run_id: str, path: Path) -> None:
    """Free: print NexCloud's bill for the stopped run (jobs.billing) and save it next to the replies.
    Informational only: a failure prints a note and the replies are untouched. Right after the stop the bill can
    still read "held"; `nextron-cloud jobs billing <run id>` shows the settled charge later."""
    try:
        b = client.jobs.billing(run_id).model_dump()
        print(json.dumps({"run_id": run_id, "billing": b.get("billing"),
                          "charge_usd": (b.get("charged_credits") or 0) / 100,
                          "token_prices_cents_per_mtok": b.get("token_prices"), "tokens_charged": b.get("usage_charged"),
                          "seconds_charged": b.get("seconds_charged"), "price_per_hour": b.get("price_per_hour")},
                         indent=1), flush=True)
        path.write_text(json.dumps(b, indent=1) + "\n", encoding="utf-8")
        print(f"bill saved to {path}", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"note: could not read the bill of {run_id} ({type(e).__name__}: {str(e)[:120]}); "
              f"see it with: nextron-cloud jobs billing {run_id}", flush=True)


# ---------------------------------------------------------------- statistics
def paired(a: list[bool], b: list[bool], n_boot: int = 10_000, seed: int = 0) -> dict:
    n = len(a)
    d = [int(x) - int(y) for x, y in zip(a, b)]
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    k, m = min(a_only, b_only), a_only + b_only
    p = 1.0 if m == 0 else min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2**m)
    return {"diff_pts": round(100 * sum(d) / n, 2),
            "ci95_pts": [round(100 * boots[int(0.025 * n_boot)], 2), round(100 * boots[min(n_boot - 1, int(0.975 * n_boot))], 2)],
            "a_only": a_only, "b_only": b_only, "mcnemar_p": p}


def pct(items: list[dict], key: str) -> str:
    return f"{100 * sum(i[key] for i in items) / len(items):.2f}%" if items else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="PAID with --yes: serve a model and ask every puzzle")
    who = r.add_mutually_exclusive_group(required=True)
    who.add_argument("--job", help="a fine-tuned job (train.py prints it)")
    who.add_argument("--base", action="store_true", help="the untrained model, served directly")
    r.add_argument("--set", choices=SETS, default="test")
    r.add_argument("--eval-file", help="instead of --set")
    r.add_argument("--out", required=True, help="replies file (JSONL); re-running resumes it")
    r.add_argument("--train-1m", default=f"{DATA}/sft_train_1m.jsonl", help="--base: where the 3 examples come from")
    r.add_argument("--tokenizer", help="a local folder with Qwen4's tokenizer (default: downloaded from Hugging Face)")
    r.add_argument("--prompt", choices=("standard", "matched"), default="standard")
    r.add_argument("--max-hours", type=float, default=2.0, help="the run stops itself after this")
    r.add_argument("--yes", action="store_true", help="PAID: start the inference run after the price check")
    for name, helptext in (("score", "free"), ("compare", "free: paired A - B")):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("replies", nargs="+" if name == "score" else 2)
        s.add_argument("--set", choices=SETS, default="test")
        s.add_argument("--eval-file", help="instead of --set")
        s.add_argument("--prompt", choices=("standard", "matched"), default="standard", help="the scoring rule")
        s.add_argument("--stop-at-mate", action="store_true",
                       help="standard prompt: a full line with moves written after the mate counts as wrong")
    sub.choices["score"].add_argument("--by-theme", action="store_true", help="also by theme group (Lichess sets)")
    a = ap.parse_args()

    if a.cmd == "run":
        from nextron_cloud import NexTron
        run(NexTron(), a)
        return
    if a.stop_at_mate and a.prompt == "matched":
        raise SystemExit("--stop-at-mate is for the standard prompt (the matched rule already accepts only the moves)")
    rows = load_rows(a.eval_file or Path(DATA) / SETS[a.set])
    if a.cmd == "score":
        for path in a.replies:
            items = scored(rows, path, a.prompt == "matched", a.stop_at_mate)
            print(f"{path}: {len(items):,} puzzles; full line {pct(items, 'full_line')}, first move "
                  f"{pct(items, 'first_move')}, legal first move {pct(items, 'legal_first')}")
            if a.by_theme:
                if not any(row["themes"] for row in rows):
                    raise SystemExit("--by-theme needs Lichess theme tags; this set has none")
                for label in THEMES + ("Other",):
                    sub_items = [i for i, row in zip(items, rows) if theme(row) == label]
                    if label == "Other" and not sub_items:
                        continue
                    print(f"  {label:20s} {len(sub_items):6,}  full line {pct(sub_items, 'full_line')}, "
                          f"first move {pct(sub_items, 'first_move')}")
        return
    m = a.prompt == "matched"
    A, B = scored(rows, a.replies[0], m, a.stop_at_mate), scored(rows, a.replies[1], m, a.stop_at_mate)
    print(f"A = {a.replies[0]}\nB = {a.replies[1]}")
    for key in ("full_line", "first_move"):
        print(key, json.dumps(paired([i[key] for i in A], [i[key] for i in B])))


if __name__ == "__main__":
    main()
