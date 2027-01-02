"""The five benchmarks of this recipe: pinned sources, test files, prompts and scorers. Used by evaluate.py.

Every model gets the same single user message per item (no examples). NexCloud renders it with the same chat template
for every model, OLMo-3-Instruct's, which adds a default "function-calling AI assistant" system line when no system
message is given; greedy decoding, one reply, at most 4,096 reply tokens (IFScale 8,192).

  ifeval      google/IFEval, 541 prompts with verifiable instructions. Scored with Google's official checker code
              (downloaded at a pinned commit, unchanged). Prompt-level strict: a prompt passes only if every one of its
              instructions is followed. Reported on 539 prompts: on keys 1122 and 1129 the requested "letter" is '#' or
              '!', and the official checker then draws a random letter on every run, so those two verdicts are not
              repeatable (instructions.py lines 1337-1345 at the pinned commit).
  guidebench  GuideBench, 3 of its 6 categories: price / hallucination / summary tasks (618 of 1,042 prompts, in
              Chinese): follow a domain guideline and answer in an exact JSON format. Strict: invalid JSON or a
              wrong field type counts as wrong.
  ifscale     IFScale: one report that must include N given words, N = 10..500 (250 prompts). Score = share of the
              words present, averaged over seeds, then over the 50 densities.
  mmlu        MMLU test (14,042 multiple-choice questions). Strict: the reply must start with the letter.
  gsm8k       GSM8K test (1,319 grade-school maths problems). Strict: the last number that follows a '####'.
  dev         Not a test set: 300 one-instruction prompts from allenai/RLVR-IFeval (shipped in data_shipped/), used
              only to choose the stage-1 learning rate; scored like IFEval. No training prompt matches one of them.
"""
from __future__ import annotations

import ast
import collections
import gzip
import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

HF = "https://huggingface.co/datasets"
GH = "https://raw.githubusercontent.com"
IFEVAL_COMMIT = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
GUIDE_COMMIT = "78c5bfa42facee34db31e4ba03ad2c3b5a04bbbc"
IFSCALE_COMMIT = "4ee2d961c9847993d8101d32be0d9b3f888ba94c"

# benchmark -> [(local path, url, sha256)]
SOURCES = {
    "ifeval": [
        ("ifeval/ifeval_input_data.jsonl",
         f"{HF}/google/IFEval/resolve/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl",
         "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"),
    ] + [
        (f"ifeval/checker/instruction_following_eval/{name}",
         f"{GH}/google-research/google-research/{IFEVAL_COMMIT}/instruction_following_eval/{name}", sha)
        for name, sha in [
            ("evaluation_lib.py", "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c"),
            ("instructions.py", "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf"),
            ("instructions_registry.py", "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc"),
            ("instructions_util.py", "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b")]
    ] + [
        ("ifeval/checker/punkt.zip",
         f"{GH}/nltk/nltk_data/1d3c34b4cfd6059986bf4bc604e5929335ab92ff/packages/tokenizers/punkt.zip",
         "51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec"),
    ],
    "guidebench": [
        (f"guidebench/{p}", f"{GH}/Dlxxx/GuideBench/{GUIDE_COMMIT}/{p}", sha) for p, sha in [
            ("data/price_tasks.json", "525c565f76012ab9c8164909364a368e47ecd0e36bd03afed4f238d6f9cd9f4d"),
            ("data/hallu_tasks.json", "ad0659efbf7323c2fa1fe68d7b02fff72f1ece24f260d2191b1a1ae80f6540af"),
            ("data/summary_tasks.json", "694e07eab41a2de3fb5ca08eca55d24ec605b91cee23b9e411e9db9095680fb0"),
            ("generate_resp.py", "b8f5c4f7115a729fa1c05b8126c2e0a18b31211f8ee2ebb370ca82ffc887387e")]
    ],
    "ifscale": [
        (f"ifscale/{p}", f"{GH}/DistylAI/distylai.github.io/{IFSCALE_COMMIT}/{p}", sha) for p, sha in [
            ("src/inputs/pruned_rules.csv", "25087d609c5b917d938237b8a6ae6ea1bf1ba04fb8b416ccc765530828b42edd"),
            ("src/runner.py", "39fc0f3f9fbe7601efbeee09944c949ae12b432434e349f37aa17ddbcd119ff9")]
    ],
    "mmlu": [
        ("mmlu/test.parquet",
         f"{HF}/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet",
         "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"),
    ],
    "gsm8k": [
        ("gsm8k/test.parquet",
         f"{HF}/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet",
         "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"),
    ],
}
TEST_SHA256 = {   # the test files behind the results
    "ifeval": "eb8c5f7ba2ead98bbc6058e59bc9886d6b463ed240be9b377d2d27a1976b6e32",
    "guidebench": "4a3ce33dbd17cc8a66c77a20c69b4a7ce27d9ea691e95c5f4d551ec536dfe6eb",
    "ifscale": "d62d68585f3f961822c21f5150577f002fec4a5caf1345c7bb347b0a228e3dac",
    "mmlu": "01b2e8e64037c887fa30b80b999c2f3b3151a7cefaeee0aa9ca23a21e8c2f16e",
    "gsm8k": "99f79b23a9bcc9f9c8b74ed6ee6bd0711d2e98df020449e32669126aad73a895",
    "dev": "e350825b09b8e072fb4977e064baa5710c96d1d4e879301b940410e9faaf0c36",
}
BENCHMARKS = list(SOURCES)                # the five test sets
DEV = "dev"   # 300 one-instruction prompts from allenai/RLVR-IFeval (shipped), used only to choose the learning rate
ALL = BENCHMARKS + [DEV]
MAX_TOKENS = {"ifscale": 8192}            # every other benchmark: 4,096
IFEVAL_RANDOM_KEYS = {1122, 1129}         # see the module docstring


def max_tokens(bench: str) -> int:
    return MAX_TOKENS.get(bench, 4096)


# ---------------------------------------------------------------- download and build
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(bench: str, raw: Path) -> None:
    for rel, url, sha in SOURCES.get(bench, []):
        dest = raw / rel
        if dest.exists() and _sha(dest.read_bytes()) == sha:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
                break
            except OSError as e:
                if attempt == 2:
                    sys.exit(f"{url}: download failed ({e})")
                print(f"  retrying {url} ({e})", flush=True)
        if _sha(data) != sha:
            sys.exit(f"{url}: sha256 {_sha(data)} is not the pinned {sha}")
        dest.write_bytes(data)
    if bench == "ifeval":
        zipfile.ZipFile(raw / "ifeval/checker/punkt.zip").extractall(raw / "ifeval/checker/nltk_data/tokenizers")


def _jl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_bytes().decode("utf-8").split("\n") if x.strip()]


def build(bench: str, raw: Path) -> list[dict]:
    """Rows of the test file, in a fixed order; every row has an "id"."""
    if bench == DEV:
        with gzip.open(Path(__file__).resolve().parent / "data_shipped/dev_prompts.jsonl.gz", "rb") as f:
            return [dict(id=f"dev-{r['key']}", **r) for r in map(json.loads, f.read().decode("utf-8").split("\n")[:-1])]
    if bench == "ifeval":
        rows = []
        for r in _jl(raw / "ifeval/ifeval_input_data.jsonl"):
            assert len(r["instruction_id_list"]) == len(r["kwargs"]), r["key"]
            rows.append({"id": f"ifeval-{r['key']}", "key": r["key"], "prompt": r["prompt"],
                         "instruction_id_list": r["instruction_id_list"], "kwargs": r["kwargs"]})
        return rows
    if bench == "mmlu":
        import pandas as pd
        rows = []
        for i, r in enumerate(pd.read_parquet(raw / "mmlu/test.parquet").itertuples()):
            choices = [str(c) for c in r.choices]
            assert len(choices) == 4 and int(r.answer) in range(4), i
            rows.append({"id": f"mmlu-test-{i:05d}", "subject": r.subject, "question": r.question,
                         "choices": choices, "answer": int(r.answer)})
        return rows
    if bench == "gsm8k":
        import pandas as pd
        rows = [{"id": f"gsm8k-test-{i:04d}", "question": r.question, "answer": r.answer}
                for i, r in enumerate(pd.read_parquet(raw / "gsm8k/test.parquet").itertuples())]
        assert all("####" in r["answer"] for r in rows)
        return rows
    if bench == "guidebench":
        src = raw / "guidebench/generate_resp.py"
        forms = {s.targets[0].id: ast.literal_eval(s.value) for s in ast.parse(src.read_text(encoding="utf-8")).body
                 if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)
                 and s.targets[0].id in ("QA_TEMPLATE", "ANSWER_TEMPLATE")}
        rows = []
        for cat, form, label, key in [("price", "QA_TEMPLATE", "CandidateAnswer", "ReferenceAnswer"),
                                      ("hallu", "ANSWER_TEMPLATE", "OptimalOption", "OptimalOption"),
                                      ("summary", "ANSWER_TEMPLATE", "OptimalOption", "OptimalOption")]:
            items = json.loads((raw / f"guidebench/data/{cat}_tasks.json").read_text(encoding="utf-8"))
            for i, item in enumerate(items):
                rows.append({"id": f"{cat}/{i}", "category": cat, "label": label,
                             "answer": item["Groundtruth"][key], "prompt": forms[form].format(**item)})
        return rows
    if bench == "ifscale":
        import pandas as pd
        template = re.search(r'initial_prompt_template = """(.*?)"""',
                             (raw / "ifscale/src/runner.py").read_text(encoding="utf-8"), re.S).group(1)
        words = pd.read_csv(raw / "ifscale/src/inputs/pruned_rules.csv", header=None)
        rows = []
        for n in range(10, 501, 10):
            for seed in range(5):
                picked = words.sample(n=n, random_state=seed).iloc[:, 0].tolist()
                lines = "\n".join(f"{i + 1}. Include the exact word: '{w}'." for i, w in enumerate(picked))
                rows.append({"id": f"d{n}_s{seed}", "num_rules": n, "seed": seed, "constraints": picked,
                             "prompt": template.replace("{CONSTRAINTS}", lines)})
        return rows
    raise ValueError(bench)


def write_test_file(bench: str, rows: list[dict], path: Path) -> bool:
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(data)
    return _sha(data) == TEST_SHA256[bench]


# ---------------------------------------------------------------- prompts
MMLU_SUFFIX = "Answer with the option's letter from the given choices directly."
GSM8K_SUFFIX = "Solve the problem step by step. Write the final answer on the last line as: #### <number>"


def messages(bench: str, row: dict) -> list[dict]:
    if bench == "mmlu":
        text = (row["question"].strip() + "\n" + "\n".join(f"{'ABCD'[k]}. {c}" for k, c in enumerate(row["choices"]))
                + "\n" + MMLU_SUFFIX)
    elif bench == "gsm8k":
        text = row["question"].strip() + "\n\n" + GSM8K_SUFFIX
    else:
        text = row["prompt"]
    return [{"role": "user", "content": text}]


# ---------------------------------------------------------------- scorers
def _ifeval_checker(raw: Path):
    import langdetect
    import nltk
    if not nltk.__version__.startswith("3.8"):
        sys.exit(f"nltk {nltk.__version__}: install nltk==3.8.1 (3.9 and later cannot load punkt/english.pickle)")
    for rel, _, sha in SOURCES["ifeval"]:
        if _sha((raw / rel).read_bytes()) != sha:
            sys.exit(f"{raw / rel} is not the pinned file; run evaluate.py prepare again")
    nltk.data.path.insert(0, str((raw / "ifeval/checker/nltk_data").resolve()))
    langdetect.DetectorFactory.seed = 0
    sys.path.insert(0, str((raw / "ifeval/checker").resolve()))
    from instruction_following_eval import evaluation_lib
    return evaluation_lib


def score_ifeval(rows: list[dict], replies: dict, raw: Path) -> list[dict]:
    """Per prompt: strict and loose pass, with Google's official functions (as its evaluation_main calls them)."""
    lib = _ifeval_checker(raw)
    out = []
    for row in rows:
        reply = replies[row["id"]]["reply"] or ""
        kwargs = [{k: v for k, v in d.items() if v is not None} for d in row["kwargs"]]
        example = lib.InputExample(key=row["key"], instruction_id_list=row["instruction_id_list"],
                                   prompt=row["prompt"], kwargs=kwargs)
        strict = lib.test_instruction_following_strict(example, {row["prompt"]: reply}).follow_instruction_list
        loose = lib.test_instruction_following_loose(example, {row["prompt"]: reply}).follow_instruction_list
        out.append({"id": row["id"], "counted": not (row["id"].startswith("ifeval-") and row["key"] in IFEVAL_RANDOM_KEYS),
                    "strict": all(strict), "loose": all(loose), "instructions": len(strict),
                    "cut_off": replies[row["id"]].get("finish_reason") == "length",
                    "instructions_strict": sum(strict)})
    return out


def parse_mc(reply: str) -> str | None:
    """Strict: the reply starts with the letter, optionally inside or before brackets and one of . : ) (for example
    'A', '(A)', 'A.', 'A)', 'A:'), then a space or the end."""
    m = re.match(r"^\(?([ABCD])\)?[.:)]?(\s|$)", (reply or "").strip())
    return m.group(1) if m else None


def parse_mc_lenient(reply: str) -> str | None:
    """Lenient: the strict letter, else the last standalone A-D."""
    hits = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", reply or "")
    return parse_mc(reply) or (hits[-1] if hits else None)


_MC_OPTION = re.compile(r"^\s*\(?([ABCD])\)?[.:)]\s+\S", re.M)
_MC_PHRASE = re.compile(r"(?i)\b(?:(?:correct\s+)?(?:answer|option|choice)\s*(?:is|would be|:)\s*:?\s*\**\(?"
                        r"|(?:described in|is|be)\s+option\s+\(?)((?-i:[ABCD]))\)?(?![A-Za-z])")
# A real leading letter: '(C)', or 'C' followed by '.', ':' or ')', or alone on its line; not the word 'A' opening a sentence.
_MC_LEAD = re.compile(r"\(([ABCD])\)|([ABCD])[.:)]|([ABCD])[ \t]*(?:\n|$)")
_DEFAULT_SYSTEM = "You are a helpful function-calling AI assistant. You do not currently have access to any functions."
_NEW_TURN = re.compile(r"\n\s*(?:user|assistant|system)\s*\n|You are a helpful function-calling")


def parse_mc_committed(reply: str) -> str | None:
    """The answer the reply commits to, wherever it stands in the model's own first turn (text after a made-up
    'user' / 'assistant' turn or a repeated default system line is ignored): an answer phrase ('the correct answer is
    C', 'Answer: C', 'option C'), else a leading letter ('C.', 'C:', 'C)', '(C)' or 'C' alone on its line, even if the
    options follow; not the word 'A' opening a sentence), else a single option line ('C. ...'). A reply that opens with the options list ('A. ...' then
    'B. ...'), or lists two or more options as option lines and names none, is an echo of the choices and counts as no
    answer."""
    t = (reply or "").strip()
    if t.startswith(_DEFAULT_SYSTEM):
        t = t[len(_DEFAULT_SYSTEM):].strip()
    m = _NEW_TURN.search(t)
    t = t[:m.start()] if m else t
    m = _MC_PHRASE.search(t)
    if m:
        return m.group(1)
    options = [o.group(1) for o in _MC_OPTION.finditer(t[:1500])]
    m = _MC_LEAD.match(t)
    if m:
        letter = next(g for g in m.groups() if g)
        # A reply that opens with the list itself ('A. ...' then 'B. ...') is an echo, not an answer.
        if not (len(options) >= 2 and options[0] == letter and options[1] == chr(ord(letter) + 1)):
            return letter
    if len(set(options)) >= 2:
        return None
    # No bare-letter fallback here: a reply that opens with the word 'A' ('A lesion ...') is not an answer.
    return options[0] if len(options) == 1 else None


NUM = r"-?\d[\d,]*(?:\.\d+)?"


def _num(s: str) -> str:
    s = s.replace(",", "").strip()
    try:
        v = float(s)
    except ValueError:
        return s
    return str(int(v)) if v == int(v) else repr(v)


def parse_gsm8k(reply: str) -> str | None:
    """The last number that directly follows a '####' (a '####' with no number after it is skipped)."""
    hits = re.findall(r"####\s*\$?\s*(" + NUM + r")", reply or "")
    return _num(hits[-1]) if hits else None


def _guide_field(text: str, field: str):
    clean = (text or "").strip()
    if clean.startswith("```json"):
        clean = clean[7:].strip()
    if clean.endswith("```"):
        clean = clean[:-3].strip()
    try:
        obj = json.loads(clean)
    except ValueError:
        return None
    return obj.get(field) if isinstance(obj, dict) else None


def _ifscale_present(text: str, word: str) -> bool:
    """Primary rule: markdown emphasis removed, lower case, the word as a substring with no letter or digit right before
    or after it ('*' in a word matches anything). On IFScale's published replies it reproduces the published per-run
    scores (all 250 runs for Claude 3.5 Haiku, 249 of 250 for GPT-4.1 mini); `evaluate_constraint` in IFScale's
    repository does not (see _ifscale_present_code)."""
    text = re.sub(r"(\*{1,2}|_{1,2})(.*?)\1", r"\2", text).lower()
    pattern = r"(?<![a-z0-9])" + re.escape(word.lower()).replace("\\*", ".*") + r"(?![a-z0-9])"
    try:
        return re.search(pattern, text) is not None
    except re.error:
        return False


def _ifscale_present_code(text: str, word: str) -> bool:
    """The stricter rule of `evaluate_constraint` in IFScale's repository (src/util.py at IFSCALE_COMMIT): markdown
    emphasis removed, lower case, split on whitespace, each token stripped of .,!?()[]{}":;*_ and matched whole. It
    counts 'diesel-powered', "word's" or 'word' in single quotes as missing the word."""
    text = re.sub(r"(\*{1,2}|_{1,2})(.*?)\1", r"\2", text)
    pattern = "^" + "".join(c if c != "*" else ".*" for c in re.escape(word.lower()).replace("\\*", "*")) + "$"
    try:
        rx = re.compile(pattern)
    except re.error:
        return False
    return any(rx.match(tok.strip('.,!?()[]{}":;*_')) for tok in text.lower().split())


def score_items(bench: str, rows: list[dict], replies: dict, raw: Path) -> list[dict]:
    """One dict per test row: {"id", "correct", ...}. replies: {id: {"reply", "finish_reason"}}."""
    if bench in ("ifeval", DEV):
        return [dict(d, correct=d["strict"]) for d in score_ifeval(rows, replies, raw)]
    out = []
    for row in rows:
        rep = replies[row["id"]]
        text, cut = rep["reply"] or "", rep.get("finish_reason") == "length"
        if bench == "mmlu":
            gold = "ABCD"[row["answer"]]
            out.append({"id": row["id"], "correct": parse_mc(text) == gold, "cut_off": cut,
                        "lenient": parse_mc_lenient(text) == gold, "answered": parse_mc(text) is not None,
                        "committed": parse_mc_committed(text) == gold,
                        "commits": parse_mc_committed(text) is not None})
        elif bench == "gsm8k":
            gold = _num(re.search(r"####\s*(" + NUM + r")", row["answer"]).group(1))
            out.append({"id": row["id"], "correct": parse_gsm8k(text) == gold, "cut_off": cut})
        elif bench == "guidebench":
            got = _guide_field(text, row["label"])
            valid = type(got) is type(row["answer"])
            out.append({"id": row["id"], "category": row["category"], "correct": valid and got == row["answer"],
                        "invalid_format": not valid, "cut_off": cut})
        elif bench == "ifscale":
            found = sum(_ifscale_present(text, w) for w in row["constraints"])
            found_code = sum(_ifscale_present_code(text, w) for w in row["constraints"])
            out.append({"id": row["id"], "num_rules": row["num_rules"], "share": 100 * found / row["num_rules"],
                        "share_code": 100 * found_code / row["num_rules"],
                        "correct": None, "cut_off": rep.get("finish_reason") != "stop"})
    return out


def summary(bench: str, items: list[dict]) -> dict:
    if bench == "ifscale":
        def density_mean(key):
            by_density = collections.defaultdict(list)
            for it in items:
                by_density[it["num_rules"]].append(it[key])
            means = [sum(v) / len(v) for _, v in sorted(by_density.items())]
            return sum(means) / len(means)
        return {"score": density_mean("share"), "score_code": density_mean("share_code"), "n": len(items),
                "did_not_stop": sum(it["cut_off"] for it in items)}
    counted = [it for it in items if it.get("counted", True)]
    s = {"score": 100 * sum(it["correct"] for it in counted) / len(counted), "n": len(counted),
         "correct": sum(it["correct"] for it in counted)}
    if bench in ("ifeval", DEV):
        s.update(loose=100 * sum(it["loose"] for it in counted) / len(counted),
                 instruction_strict=100 * sum(it["instructions_strict"] for it in counted)
                 / sum(it["instructions"] for it in counted),
                 not_counted=[it["id"] for it in items if not it["counted"]],
                 cut_off_all=sum(it["cut_off"] for it in items))
    if bench == "mmlu":
        commits = [it for it in counted if it["commits"]]
        s.update(lenient=100 * sum(it["lenient"] for it in counted) / len(counted),
                 no_letter=sum(not it["answered"] for it in counted),
                 committed=100 * sum(it["committed"] for it in counted) / len(counted), commits=len(commits),
                 committed_when_commits=100 * sum(it["committed"] for it in commits) / max(len(commits), 1))
    if bench == "guidebench":
        s["invalid_format"] = sum(it["invalid_format"] for it in counted)
    if bench != "ifeval":
        s["cut_off"] = sum(it["cut_off"] for it in counted)
    return s
