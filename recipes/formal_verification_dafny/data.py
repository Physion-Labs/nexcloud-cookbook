"""Build the Dafny data: training, validation, dev, test and AlgoVeri files.

Free and local: no NexCloud call. The only network use is the download of the pinned public sources.

What it does
1. Downloads the sources at pinned revisions into <out>/raw/ and keeps each file only if its sha256 matches
   (--raw uses copies you already have; the same checks apply):
     Vericoding (GitHub Beneficial-AI-Foundation/vericoding @ b265a3b2): benchmarks/dafny_tasks.jsonl,
       src/dafny/prompts.yaml and the 1,030 reference solutions in vericoded/dafny/ that the training and validation
       rows use;
     formal-disco (HF metareflection/formal-disco @ 66645e13): programs shard 0 (all Dafny programs) and runs;
     dafny-disco (HF metareflection/dafny-disco @ 4fc7b5ad): 2 shards;
     ReForm Python2Dafny (HF Veri-Code/ReForm-Python2Dafny-Dataset @ a21081d2): python2dafny_18k.json;
     AlgoVeri (HF zzzzzhy/algoveri @ a220ba99): dafny.jsonl.
2. Turns each source program into a task in Vericoding's format: the given preamble and method specification, and
   the answer [helpers, method body]. Vericoding tasks are used as published; for formal-disco, dafny-disco and ReForm
   programs one compiled method with an `ensures` clause becomes the target, and the declarations it needs become the
   given preamble.
3. Keeps the tasks listed in data_ids.json, in its order. That list holds the tasks whose reference answer passes the
   Dafny checker of evaluate.py, whose specification is not trivially satisfiable (for converted programs: none
   of nine trivial bodies verifies), that are not near-duplicates of a dev or test task, and that are not
   duplicates of each other.
4. Writes the prompt of every task: Vericoding's own generate_code prompt with the task file; the training answer is
   the JSON array [helpers, body], the reply format the checker reads.

Output (in --out):
  sft_train.jsonl     27,651 rows: Vericoding 887, ReForm 5,339, formal-disco 7,537, dafny-disco 13,888 (upload)
  sft_val.jsonl       143 rows: the dev tasks with a reference solution (validation loss; upload)
  dev.jsonl           150 dev tasks; test.jsonl 300 test tasks (Vericoding); algoveri.jsonl 36 AlgoVeri tasks
                      (id, source, preamble, helpers_given, spec, postamble, messages); never upload
  stats.json          counts and the sha256 of every file
Disk: about 0.9 GB (the downloads are kept in raw/). Memory: about 3 GB. Time: the download, then 1-2 minutes.

--exclude-source (repeatable) leaves a source out of the training file and writes
sft_train_without_<names>.jsonl instead: vericoding_train, verified_cogen (Vericoding training rows from that
source), reform, formal_disco, formal_disco_claude (formal-disco programs written by Claude models), dafny_disco.

Run from the repository root (--out defaults to recipes/formal_verification_dafny/data):
  python recipes/formal_verification_dafny/data.py
With the pinned packages every file is byte-identical to the one behind README.md; stats.json says whether it matches.

Licences: see README.md.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import bracket_problems, declared_names, mask  # noqa: E402

HERE = Path(__file__).resolve().parent
IDS = HERE / "data_ids.json"
HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
GH = "https://raw.githubusercontent.com/Beneficial-AI-Foundation/vericoding/b265a3b2bce31e09d264306f419e810d02f98f44/"
FD = ("metareflection/formal-disco", "66645e13f4a0e0c1e5cc06eb93038dec5018931a")
DDI = ("metareflection/dafny-disco", "4fc7b5adfe36c8402a718311be3e1b3d225530f1")
RF = ("Veri-Code/ReForm-Python2Dafny-Dataset", "a21081d25035102702473288d5a89d3ac16024af")
AV = ("zzzzzhy/algoveri", "a220ba993dc735fa9250168c44ad895e7d2b4d02")
SOURCES = {
    "vericoding/benchmarks/dafny_tasks.jsonl": (
        GH + "benchmarks/dafny_tasks.jsonl", "1b9b8e7c5b419a0190e5f1e3a2ffbc945b66cdbeddb3f3db0e2be63808ac98ca"),
    "vericoding/src/dafny/prompts.yaml": (
        GH + "src/dafny/prompts.yaml", "d84152f163004bd0c555d09fbcbdd29c26e7f59fad0deb214085e278c79cdbe5"),
    "formal_disco_programs_0.parquet": (
        HF.format(repo=FD[0], rev=FD[1], path="programs/train-00000-of-00002.parquet"),
        "49bd280d882377d8c4c6178192f7ebd0b992863060cc8ee097db57081ac7e9dc"),
    "formal_disco_runs.parquet": (
        HF.format(repo=FD[0], rev=FD[1], path="runs/train-00000-of-00001.parquet"),
        "ae6aeba396f9b7db9bb7bb3231355abd47463f447f96774aca647ad568ece679"),
    "dafny_disco_0.parquet": (
        HF.format(repo=DDI[0], rev=DDI[1], path="data/train-00000-of-00002.parquet"),
        "49b7ed74075af1db97eb30d9c7897f031c1088165b99af6d9a5ddcc6324295fa"),
    "dafny_disco_1.parquet": (
        HF.format(repo=DDI[0], rev=DDI[1], path="data/train-00001-of-00002.parquet"),
        "17ea263c7aebc3d5442021ebc76daa5cf57b2af961cc1f5521c5b31a65f01adc"),
    "python2dafny_18k.json": (
        HF.format(repo=RF[0], rev=RF[1], path="python2dafny_18k.json"),
        "cff59e7d673eb10c2dc529322807e00d4d2723948bd50e77349d464a94526c63"),
    "algoveri_dafny.jsonl": (
        HF.format(repo=AV[0], rev=AV[1], path="dafny.jsonl"),
        "f933a98def137b1d5aabe460b61db4edceb06c749ba45c8d45d1b7cd34f526b1"),
}
VERICODED_DIGEST = "003059029b0a720e60c5912fb566bca846b7664478d756608d5e3912dcd1ce32"
PREFIX = {"formal_disco": "v2a_fdisco:", "dafny_disco": "v2b_ddisco:"}
EXCLUDABLE = ("vericoding_train", "verified_cogen", "reform", "formal_disco", "formal_disco_claude", "dafny_disco")
EXPECTED_SHA256 = {
    "sft_train.jsonl": "bc55bd43e7bfd3415fcf1c69d9ab207fa518845702a4270e8a448582b88ea818",
    "sft_val.jsonl": "b712e563018e49effafb37bbdcf2103944a1fedf504426946fe119db731d6a00",
    "dev.jsonl": "2141a3218fa8611d79ed33842dd9eb0599452fe57a42bb83546cf99d4e47075c",
    "test.jsonl": "a1e7fa0f01f88f31e4175e1720a6fc30522c6e6783059a351214d3e53dca84b9",
    "algoveri.jsonl": "9d1b62cf3ba0e84a3a0bc5ff04059cc3b6fb1ced16b82ea05f5bb0d108bc8058",
}


# ------------------------------------------------------------------ task conversion -------------------------------
PLACEHOLDER = "{\n  assume {:axiom} false;\n}"
IDENT = re.compile(r"(?<![\w'?])[A-Za-z_][\w'?]*")


def depths(masked: str) -> list:
    d, out = 0, []
    for ch in masked:
        out.append(d)
        if ch in "([{":
            d += 1
        elif ch in ")]}":
            d -= 1
    return out


def match_open_brace(masked: str, close: int) -> int:
    d = 0
    for k in range(close, -1, -1):
        if masked[k] == "}":
            d += 1
        elif masked[k] == "{":
            d -= 1
            if d == 0:
                return k
    return -1


def yaml_block(text: str, key: str) -> str:
    lines = text.split("\n")
    i = lines.index(f"{key}: |")
    out = []
    for ln in lines[i + 1:]:
        if ln and not ln.startswith("  "):
            break
        out.append(ln[2:])
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out) + "\n"


def render_dafny(it: dict) -> str:
    return ("// <vc-preamble>\n" + it["preamble"] + "\n// </vc-preamble>\n\n// <vc-helpers>\n// </vc-helpers>\n\n"
            "// <vc-spec>\n" + it["spec"] + "\n// </vc-spec>\n// <vc-code>\n" + it["task_code_placeholder"]
            + "\n// </vc-code>\n")


def split_vericoded(text: str) -> dict | None:
    m = re.match(r"(?s)(.*?)\s*// <vc-helpers>\n(.*?)\n?// </vc-helpers>\s*// <vc-spec>\n(.*?)\n?// </vc-spec>\s*"
                 r"// <vc-code>\n(.*?)\n?// </vc-code>\s*(.*)$", text)
    if not m:
        return None
    return dict(zip(("preamble", "helpers", "spec", "code", "postamble"), m.groups()))


OUT_OF_SCOPE2 = re.compile(r"(?<![\w'?])(iterator|include|refines|export)(?![\w'?])")
MODS = r"(?:(?:ghost|static|opaque|least|greatest|twostate|abstract|inductive|copredicate|replaceable)\s+)*"
KW = r"(method|function|predicate|lemma|datatype|codatatype|type|newtype|const|class|trait|module|constructor|import|var)"
DECL_START = re.compile(rf"(?<![\w'?.]){MODS}{KW}(?![\w'?])")
NAME = r"[A-Za-z_][\w'?]*"
TYPE_KINDS = {"datatype", "codatatype", "type", "newtype"}
CONTAINERS = {"class", "trait", "module"}
CALLABLES = {"method", "function", "predicate", "lemma", "constructor"}
GIVEN_KINDS = TYPE_KINDS | CONTAINERS | {"function", "predicate", "const", "var", "constructor", "import"}


class ParseError(Exception):
    pass


def parse_tree(src: str) -> list[dict]:
    masked, probs = mask(src)
    if probs:
        raise ParseError("lex:" + ",".join(probs))
    if bracket_problems(masked):
        raise ParseError("unbalanced_brackets")
    dep = depths(masked)
    lines_o, lines_m = src.split("\n"), masked.split("\n")
    line_off = [0]
    for ln in lines_o:
        line_off.append(line_off[-1] + len(ln) + 1)

    def line_of(pos):
        lo, hi = 0, len(lines_o) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if line_off[mid] <= pos:
                lo = mid
            else:
                hi = mid - 1
        return lo

    out: list[dict] = []

    def scan(lo: int, hi: int, level: int, parent: int | None, pkind: str | None):
        starts = []
        for m in DECL_START.finditer(masked, lo, hi):
            if dep[m.start()] != level:
                continue
            kind = m.group(1)
            if kind == "var":
                if pkind not in ("class", "trait"):
                    continue
                stmt = re.match(r"[^;\n]*", masked[m.end():hi]).group(0)
                if ":=" in stmt or ":|" in stmt:
                    continue
            starts.append((m.start(), kind))
        seg = []
        for pos, _ in starts:
            li = line_of(pos)
            if masked[line_off[li]:pos].strip():
                raise ParseError("declaration_not_at_line_start")
            while li > 0 and line_off[li - 1] >= lo and not lines_m[li - 1].strip() and lines_o[li - 1].strip():
                li -= 1
            seg.append(max(line_off[li], lo))
        if not starts:
            if masked[lo:hi].strip():
                raise ParseError("unparsed_text" if level == 0 else "unparsed_container_text")
            return
        if masked[lo:seg[0]].strip():
            raise ParseError("unparsed_top_level_text" if level == 0 else "unparsed_container_text")
        for k, ((pos, kind), s0) in enumerate(zip(starts, seg)):
            end = seg[k + 1] if k + 1 < len(starts) else hi
            while end > s0 and masked[end - 1].isspace():
                end -= 1
            core = masked[pos:end]
            d = {"kind": kind, "parent": parent, "s0": s0, "end": end, "core": pos, "body": None,
                 "ghost": bool(re.match(r"\s*ghost\b", core)), "level": level}
            if kind == "constructor":
                nm = re.match(rf"{MODS}constructor\s*(?:\{{\s*:[^}}]*\}}\s*)*({NAME})?", core)
                d["names"] = [nm.group(1)] if nm and nm.group(1) else []
            elif kind == "import":
                nm = re.match(rf"import\s+(?:opened\s+)?({NAME})", core)
                d["names"] = []
            elif kind == "var":
                nm = re.match(rf"{MODS}var\s*(?:\{{\s*:[^}}]*\}}\s*)*((?:{NAME}\s*,\s*)*{NAME})\s*:", core)
                if not nm:
                    raise ParseError("field_without_type")
                d["names"] = [x.strip() for x in nm.group(1).split(",")]
            else:
                nm = re.match(rf"{MODS}{KW}\s*(?:\{{\s*:[^}}]*\}}\s*)*({NAME})", core)
                if not nm:
                    raise ParseError(f"no_name:{kind}")
                d["names"] = [nm.group(2)]
            idx = len(out)
            out.append(d)
            if kind in CALLABLES:
                mt = masked[s0:end]
                if not mt.endswith("}"):
                    if pkind == "trait" or d.get("in_trait"):
                        continue
                    raise ParseError(f"bodyless_{kind}")
                j = match_open_brace(mt, len(mt) - 1)
                if j < 0 or mt[j + 1:].lstrip().startswith(":"):
                    if pkind == "trait":
                        continue
                    raise ParseError(f"bodyless_{kind}")
                d["body"] = s0 + j
            elif kind in CONTAINERS:
                mt = masked[s0:end]
                if not mt.endswith("}"):
                    raise ParseError(f"bodyless_{kind}")
                j = match_open_brace(mt, len(mt) - 1)
                if j < 0 or j < pos - s0:
                    raise ParseError(f"bodyless_{kind}")
                d["open"], d["close"] = s0 + j, end - 1
                scan(s0 + j + 1, end - 1, level + 1, idx, kind)
    scan(0, len(src), 0, None, None)
    if not out:
        raise ParseError("no_declarations")
    return out


def chain(decls: list[dict], k: int) -> list[int]:
    c, p = [], decls[k]["parent"]
    while p is not None:
        c.append(p)
        p = decls[p]["parent"]
    return c[::-1]


def own_masked(src_m: str, decls: list[dict], k: int) -> str:
    d = decls[k]
    if d["kind"] in CONTAINERS:
        return src_m[d["core"]:d["open"]]
    return src_m[d["core"]:d["end"]]


def convert_one(uid: str, src: str) -> tuple[dict | None, str, dict]:
    masked = mask(src)[0]
    oos = OUT_OF_SCOPE2.search(masked)
    if oos:
        return None, f"out_of_scope:{oos.group(1)}", {}
    try:
        decls = parse_tree(src)
    except ParseError as e:
        return None, f"parse:{e}", {}
    nested = any(d["kind"] in CONTAINERS or d["kind"] == "import" for d in decls)
    by_name = collections.defaultdict(set)
    for k, d in enumerate(decls):
        names = set(d["names"])
        if d["kind"] in ("datatype", "codatatype"):
            names |= declared_names(masked[d["s0"]:d["end"]])
        for n in names:
            by_name[n].add(k)
    if not nested:
        if any(len(v) > 1 for v in by_name.values()):
            return None, "parse:" + ("duplicate_declaration_name" if collections.Counter(
                n for d in decls for n in d["names"]).most_common(1)[0][1] > 1 else "name_collision"), {}

    own = [own_masked(masked, decls, k) for k in range(len(decls))]
    children = collections.defaultdict(list)
    for k, d in enumerate(decls):
        children[d["parent"]].append(k)

    def head(k):
        return masked[decls[k]["core"]:decls[k]["body"]]

    def scopes_of(k):
        out, p = [], decls[k]["parent"]
        while p is not None:
            out.append(p)
            p = decls[p]["parent"]
        return out + [None]

    def split_refs(text_masked: str, self_k: int) -> tuple[set, set]:
        bare, dotted = set(), set()
        for m in IDENT.finditer(text_masked):
            n, j = m.group(0), m.start()
            c = by_name.get(n)
            if not c:
                continue
            c = c - {self_k}
            if not c:
                continue
            if not nested:
                bare |= c
                continue
            k = j - 1
            while k >= 0 and text_masked[k] in " \t\n":
                k -= 1
            if k >= 0 and text_masked[k] == "." and not (k >= 1 and text_masked[k - 1] == "."):
                dotted.add(n)
                continue
            if self_k in by_name[n]:
                continue
            for sc in scopes_of(self_k):
                hit = {x for x in c if decls[x]["parent"] == sc}
                if hit:
                    bare |= hit
                    break
            else:
                bare |= {x for x in c if decls[x]["parent"] is not None
                         and decls[decls[x]["parent"]]["kind"] in ("trait", "module")}
        return bare, dotted

    cache = {}

    def refs_of(k):
        if k not in cache:
            cache[k] = split_refs(own[k], k)
        return cache[k]

    def admitted(c, live):
        p = decls[c]["parent"]
        return (p in live) if p is not None else (decls[c]["kind"] in TYPE_KINDS or c in live)

    def expand(start, ctx=frozenset(), stop=None, extra=None, start_dotted=()):
        S, todo, D = set(), list(start), set(start_dotted)
        while True:
            while todo:
                x = todo.pop()
                if x in S or x == stop:
                    continue
                S.add(x)
                b, d = refs_of(x)
                todo += b
                D |= d
                if extra:
                    todo += extra(x)
            live = S | set(ctx) | {p for x in S for p in scopes_of(x) if p is not None}
            new = {c for n in D for c in by_name.get(n, ()) if c not in S and c != stop and admitted(c, live)}
            if not new:
                return S
            todo = list(new)

    def reach(k: int) -> set:
        b, d = refs_of(k)
        return expand(b, ctx=frozenset(chain(decls, k)), stop=k, start_dotted=d)

    def resolves_to(x, target, live) -> bool:
        b, d = refs_of(x)
        return target in b or (any(n in d for n in decls[target]["names"]) and admitted(target, live))

    def scaffolding(c: int) -> list[int]:
        if decls[c]["kind"] == "trait":
            return [x for x in children[c] if decls[x]["body"] is None or decls[x]["kind"] in
                    ("var", "const", "function", "predicate", "import")]
        if decls[c]["kind"] == "class":
            return [x for x in children[c] if decls[x]["kind"] in ("var", "constructor", "import")
                    or "Valid" in decls[x]["names"]]
        return [x for x in children[c] if decls[x]["kind"] == "import"]

    cands = [k for k, d in enumerate(decls) if d["kind"] == "method" and not d["ghost"] and d["body"] is not None
             and "Main" not in d["names"] and re.search(r"(?<![\w'?])ensures(?![\w'?])", head(k))]
    if not cands:
        return None, "no_compiled_method_with_ensures", {}
    score = {k: (sum(decls[x]["kind"] in ("method", "lemma") for x in reach(k)),
                 len(masked[decls[k]["body"]:decls[k]["end"]]), -k) for k in cands}
    first_reason = None
    for t in sorted(cands, key=lambda k: score[k], reverse=True):
        item, why, info = _convert_target(uid, src, masked, decls, t, split_refs, expand, reach, resolves_to,
                                           children, scaffolding, nested)
        if item is not None:
            info["n_candidates"] = len(cands)
            info["target_rank"] = sorted(cands, key=lambda k: score[k], reverse=True).index(t)
            return item, "", info
        if first_reason is None:
            first_reason = why
        if not nested:
            break
    return None, first_reason, {}


def _convert_target(uid, src, masked, decls, t, split_refs, expand, reach, resolves_to, children, scaffolding, nested):
    R = reach(t)
    tchain = chain(decls, t)
    hb, hd = split_refs(masked[decls[t]["core"]:decls[t]["body"]], t)
    imports = {x for x in range(len(decls)) if decls[x]["kind"] == "import" and decls[x]["parent"] in set(tchain) | {None}}
    seeds = set(hb) | set(tchain) | imports
    seeds |= {x for x in R if decls[x]["kind"] in TYPE_KINDS | {"class", "trait"}}

    def extra(x):
        return chain(decls, x) + (scaffolding(x) if decls[x]["kind"] in CONTAINERS else [])

    def close(seed_set, dotted=()):
        return expand(seed_set, ctx=frozenset(tchain), stop=t, extra=extra, start_dotted=dotted)

    G = close(seeds, hd)
    moved = set()
    while True:
        H = {x for x in R - G - {t} if decls[x]["kind"] not in CONTAINERS}
        out_scope = [x for x in H if decls[x]["parent"] != decls[t]["parent"]]
        if not out_scope:
            break
        bad = [x for x in out_scope if decls[x]["kind"] not in ("function", "predicate", "const")]
        if bad:
            return None, "helper_outside_target_scope", {}
        moved |= set(out_scope)
        G = close(G | set(out_scope), hd)
    for x in sorted(G):
        abstract_trait_member = (decls[x]["body"] is None and decls[x]["kind"] in CALLABLES
                                 and decls[x]["parent"] is not None and decls[decls[x]["parent"]]["kind"] == "trait")
        if decls[x]["kind"] not in GIVEN_KINDS and not abstract_trait_member:
            return None, (f"spec_needs_{decls[x]['kind']}" if not nested else f"given_needs_{decls[x]['kind']}"), {}
    live = G | set(tchain) | {p for x in G for p in chain(decls, x)}
    if any(resolves_to(x, t, live) for x in G):
        return None, ("preamble_refers_to_target" if not nested else "given_refers_to_target"), {}
    H = {x for x in R - G - {t} if decls[x]["kind"] not in CONTAINERS}
    keep = G | H | {t}
    for x in list(keep):
        keep |= set(chain(decls, x))

    def text(k):
        return src[decls[k]["s0"]:decls[k]["end"]]

    def render(k):
        d = decls[k]
        if d["kind"] not in CONTAINERS:
            return text(k)
        mem = [render(x) for x in children[k] if x in keep and x not in H and x != t]
        return container_open(k) + ("\n" + "\n\n".join(mem) if mem else "") + "\n" + container_close(k)

    def container_open(k):
        d = decls[k]
        return src[d["s0"]:d["open"] + 1]

    def container_close(k):
        d = decls[k]
        ls = src.rfind("\n", 0, d["close"]) + 1
        pre = src[ls:d["close"]]
        return (pre if not pre.strip() else "") + "}"

    preamble, parent = "", None
    for c in tchain + [t]:
        for x in children[parent]:
            if x in keep and x not in H and x != t and x != c:
                preamble += ("" if not preamble else "\n" if preamble.endswith("{") else "\n\n") + render(x)
        if c != t:
            preamble += ("" if not preamble else "\n" if preamble.endswith("{") else "\n\n") + container_open(c)
        parent = c
    postamble = "\n".join(container_close(c) for c in reversed(tchain))
    dt = decls[t]
    indent = src[src.rfind("\n", 0, dt["core"]) + 1:dt["core"]] if tchain else ""
    if indent.strip():
        indent = ""
    spec = (indent + src[dt["core"]:dt["body"]]).rstrip()
    code = src[dt["body"]:dt["end"]]
    helpers = "\n\n".join(text(x) for x in sorted(H))
    item = {"id": uid, "source": "reform", "source_id": uid, "preamble": preamble, "helpers_given": "", "spec": spec,
            "postamble": postamble, "task_code_placeholder": PLACEHOLDER, "target": dt["names"][0],
            "gold": {"helpers": helpers, "code": code}}
    leaves = [k for k in range(len(decls)) if decls[k]["kind"] not in CONTAINERS]
    info = {"n_decls": len(leaves), "n_given": len([x for x in G if decls[x]["kind"] not in CONTAINERS]),
            "n_helpers": len(H), "n_dropped_unreachable": len([x for x in leaves if x not in keep]),
            "nested": nested, "container_depth": len(tchain), "n_moved_to_given": len(moved),
            "target_container_kind": decls[tchain[-1]]["kind"] if tchain else "",
            "containers": sorted({decls[x]["kind"] for x in keep if decls[x]["kind"] in CONTAINERS})}
    return item, "", info



# ------------------------------------------------------------------ prompts and rows -----------------------------
def render_dafny_v2(it: dict) -> str:
    base = render_dafny(it)
    return base + it["postamble"] + "\n" if it.get("postamble") else base


def prompt(it: dict, template: str, with_postamble: bool) -> list[dict]:
    code = render_dafny_v2(it) if with_postamble else render_dafny(it)
    return [{"role": "user", "content": template.format(max_iterations=1, placeholder_count=2, code=code)}]


def sft_row(it: dict, template: str, with_postamble: bool) -> str:
    answer = json.dumps([it["gold"]["helpers"], it["gold"]["code"]], ensure_ascii=False)
    msgs = prompt(it, template, with_postamble) + [{"role": "assistant", "content": answer}]
    return json.dumps({"messages": msgs}, ensure_ascii=False) + "\n"


def eval_row(it: dict, template: str) -> str:
    keep = {k: it[k] for k in ("id", "source", "preamble", "helpers_given", "spec", "postamble")}
    return json.dumps({**keep, "messages": prompt(it, template, False)}, ensure_ascii=False) + "\n"


# ------------------------------------------------------------------ sources ---------------------------------------
def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=600) as r, tmp.open("wb") as f:
        for c in iter(lambda: r.read(1 << 22), b""):
            f.write(c)
    tmp.replace(dest)


def get_sources(raw: Path, vericoded: dict) -> None:
    for name, (url, want) in SOURCES.items():
        p = raw / name
        if not p.exists():
            print(f"downloading {url} ...", flush=True)
            fetch(url, p)
        if sha(p) != want:
            sys.exit(f"{p}: sha256 differs from the pinned file; delete it and run again")
    vdir = raw / "vericoding/vericoded/dafny"
    missing = [f for f in vericoded.values() if not (vdir / f).exists()]
    if missing:
        print(f"downloading {len(missing)} Vericoding reference solutions ...", flush=True)
        with cf.ThreadPoolExecutor(8) as ex:
            list(ex.map(lambda f: fetch(GH + "vericoded/dafny/" + f, vdir / f), missing))
    h = hashlib.sha256()
    for _, f in sorted(vericoded.items()):
        h.update(f.encode() + b"\0" + hashlib.sha256((vdir / f).read_bytes()).digest())
    if h.hexdigest() != VERICODED_DIGEST:
        sys.exit(f"{vdir}: the reference solutions differ from the pinned files")


def vericoding_items(raw: Path, vericoded: dict) -> dict:
    items = {}
    for line in (raw / "vericoding/benchmarks/dafny_tasks.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        t = json.loads(line)
        it = {"id": t["id"], "source": t["source"], "preamble": t["vc-preamble"], "helpers_given": t["vc-helpers"],
              "spec": t["vc-spec"], "postamble": t["vc-postamble"], "task_code_placeholder": t["vc-code"]}
        f = vericoded.get(t["id"])
        if f:
            g = split_vericoded((raw / "vericoding/vericoded/dafny" / f).read_text(encoding="utf-8"))
            it["gold"] = {"helpers": g["helpers"], "code": g["code"]}
        items[t["id"]] = it
    return items


def reform_programs(raw: Path) -> dict:
    out = {}
    for r in json.loads((raw / "python2dafny_18k.json").read_text(encoding="utf-8")):
        m = re.fullmatch(r"(?s)\s*```(?:dafny)?[ \t]*\n(.*?)\n?```\s*", r["output"])
        if m:
            out[f"reform:{r['uuid']}"] = m.group(1) + "\n"
    return out


def disco_programs(raw: Path) -> tuple[dict, set]:
    import pyarrow.parquet as pq
    runs = {r["run_id"]: r["model"] for r in pq.read_table(raw / "formal_disco_runs.parquet").to_pylist()}
    progs, claude = {}, set()
    for r in pq.read_table(raw / "formal_disco_programs_0.parquet", columns=["id", "run_id", "content"]).to_pylist():
        if r["run_id"].startswith("dafny"):
            uid = PREFIX["formal_disco"] + hashlib.sha256(r["id"].encode("utf-8")).hexdigest()[:24]
            progs[uid] = r["content"]
            if runs[r["run_id"]].startswith("Claude"):
                claude.add(uid)
    for shard in ("dafny_disco_0.parquet", "dafny_disco_1.parquet"):
        for r in pq.read_table(raw / shard, columns=["id", "content"]).to_pylist():
            progs[PREFIX["dafny_disco"] + hashlib.sha256(r["id"].encode("utf-8")).hexdigest()[:24]] = r["content"]
    return progs, claude


def converted(uid: str, src: str) -> dict:
    it, why, _ = convert_one(uid, src)
    if it is None:
        sys.exit(f"{uid}: conversion failed ({why}); the source differs from the pinned one")
    return it


def algoveri_items(raw: Path, keep: list) -> list[dict]:
    def block(s, tag):
        a, b = f"// <{tag}>", f"// </{tag}>"
        assert s.count(a) == 1 and s.count(b) == 1, tag
        return s.split(a)[1].split(b)[0]

    rows = {r["problem_id"]: r for r in map(json.loads, (raw / "algoveri_dafny.jsonl").read_text(
        encoding="utf-8").splitlines()) if r}
    out = []
    for aid, pid in keep:
        s = rows[pid]["spec"]
        out.append({"id": aid, "source": "algoveri", "preamble": block(s, "preamble").strip("\n"), "helpers_given": "",
                    "spec": block(s, "spec").strip("\n"), "postamble": s.split("// </code>")[1].strip("\n"),
                    "task_code_placeholder": PLACEHOLDER})
    return out


# ------------------------------------------------------------------ main ------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Build the Dafny training, validation and evaluation files.")
    ap.add_argument("--out", default="recipes/formal_verification_dafny/data")
    ap.add_argument("--raw", help="folder with the source files already downloaded (default: <out>/raw)")
    ap.add_argument("--exclude-source", action="append", choices=EXCLUDABLE, default=[],
                    help="leave this source out of the training file (repeatable)")
    a = ap.parse_args()
    out = Path(a.out)
    raw = Path(a.raw) if a.raw else out / "raw"
    ids = json.loads(IDS.read_text(encoding="utf-8"))
    get_sources(raw, ids["vericoded_files"])
    tmpl = yaml_block((raw / "vericoding/src/dafny/prompts.yaml").read_text(encoding="utf-8"), "generate_code")
    vc = vericoding_items(raw, ids["vericoded_files"])
    print("converting programs ...", flush=True)
    rprog = reform_programs(raw)
    dprog, claude = disco_programs(raw)

    groups = collections.OrderedDict()
    groups["vericoding_train"] = [(i, sft_row(vc[i], tmpl, False)) for i in ids["vericoding_train"]]
    groups["reform"] = [(i, sft_row(converted(i, rprog[i]), tmpl, True)) for i in ids["reform"]]
    groups["disco"] = [(i, sft_row(converted(i, dprog[i]), tmpl, True)) for i in ids["disco"]]
    label = {i: "vericoding_train" for i in ids["vericoding_train"]}
    label |= {i: "reform" for i in ids["reform"]}
    label |= {i: "formal_disco" if i.startswith(PREFIX["formal_disco"]) else "dafny_disco" for i in ids["disco"]}

    def excluded(i):
        x = set(a.exclude_source)
        return (label[i] in x or ("verified_cogen" in x and label[i] == "vericoding_train"
                                  and vc[i]["source"] == "verified_cogen")
                or ("formal_disco_claude" in x and i in claude))

    train = [(i, row) for g in groups.values() for i, row in g if not excluded(i)]
    dropped = collections.Counter(label[i] for g in groups.values() for i, _ in g if excluded(i))
    name = "sft_train.jsonl" if not a.exclude_source else \
        "sft_train_without_" + "_".join(sorted(set(a.exclude_source))) + ".jsonl"

    files = {name: "".join(row for _, row in train),
             "sft_val.jsonl": "".join(sft_row(vc[i], tmpl, False) for i in ids["vericoding_val"]),
             "dev.jsonl": "".join(eval_row(vc[i], tmpl) for i in ids["dev"]),
             "test.jsonl": "".join(eval_row(vc[i], tmpl) for i in ids["test"]),
             "algoveri.jsonl": "".join(eval_row(it, tmpl) for it in algoveri_items(raw, ids["algoveri"]))}
    out.mkdir(parents=True, exist_ok=True)
    stats = {"rows": {}, "sha256": {}, "matches_reported_files": {}, "training_rows_by_source": {},
             "excluded_sources": sorted(set(a.exclude_source)), "training_rows_dropped": dict(dropped)}
    for fn, text in files.items():
        (out / fn).write_text(text, encoding="utf-8")
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        stats["rows"][fn], stats["sha256"][fn] = text.count("\n"), h
        stats["matches_reported_files"][fn] = h == EXPECTED_SHA256.get(fn)
    stats["training_rows_by_source"] = dict(collections.Counter(label[i] for i, _ in train))
    stats["training_rows_written_by_claude_models"] = sum(i in claude for i, _ in train)
    stats["training_rows_vericoding_by_benchmark"] = dict(sorted(collections.Counter(
        vc[i]["source"] for i, _ in train if label[i] == "vericoding_train").items()))
    stats["test_tasks_by_source"] = dict(sorted(collections.Counter(vc[i]["source"] for i in ids["test"]).items()))
    (out / "stats.json").write_text(json.dumps(stats, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("rows", "matches_reported_files", "training_rows_by_source",
                                            "training_rows_dropped")}, indent=1))


if __name__ == "__main__":
    main()
