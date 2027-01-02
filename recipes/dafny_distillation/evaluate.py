"""Serve a model on NexCloud, ask every Dafny task, score the replies with Dafny 4.11.0 in a local Docker sandbox,
and print the distillation recipe's tables.

Models (README.md): base Qwen3.5-4B (served directly, `run --base`), the gold-only 4B (files gold_only_*), the student =
4B on gold + verified teacher answers, the 27B teacher, and the matched pair G (gold targets) / H (teacher targets)
on the 150-task dev set. Test = 300 held-out Vericoding tasks, read once. generate.py and data.py reuse this file's
checker, sandbox and run helpers.

  run          PAID with --yes: start an inference run of --job (a fine-tuned model) or --base (the untrained
               --model, default qwen3.5-4b), send every task of --set (test or dev) not yet in --out (50 prompts per
               call), stop the run (also on Ctrl-C or an error). Without --yes it prints the run's price.
               Re-running the same command asks only the missing tasks.
  build-image  Free: builds the Docker image `nexcloud-dafny-check:4.11.0` (Ubuntu 24.04 at a pinned digest and the
               official Dafny 4.11.0 release, sha256-checked). Needs Docker and network access for the build only.
  score        Free, needs Docker: checks every reply with Dafny and writes <replies>.scored.jsonl (one verdict per
               task, with the checker's `reason`), then prints the pass rate overall and by source.
  summary      Free: pass rates overall, by source and by source group, from .scored.jsonl files.
  table        Free: from results/replies/*.scored.jsonl, the test table (/300 by source for base, gold-only, student,
               teacher), student - gold-only and student vs teacher (retained %), and the matched dev table (gold vs teacher targets) with
               failure reasons. Stops if any verdict is a checker infrastructure error
               (infra_error). Paired 95% percentile bootstrap CI (10,000 resamples, random.Random(0), tasks
               resampled jointly) and exact two-sided McNemar p on the tasks only one model verifies.
  compare      Free: paired difference A - B in points from two .scored.jsonl files of the same set.

How a task is sent: the row's user message exactly as stored (Vericoding's generate_code prompt), no system prompt;
greedy (temperature 0), one reply, max_tokens 4,096.

How a reply is scored (all must hold for a pass):
  1. The reply gives the two fragments [helpers, code] as a JSON array (first ```json block, else the outermost
     [...]), or as `// <vc-helpers>` / `// <vc-code>` sections; a restated spec or preamble must equal the given one.
  2. Each fragment lexes cleanly and brackets balance; `code` is exactly one { ... } block. No `assume`, `expect`,
     `include`, `import`, `module`, `refines`, `extern`, `opened`, `decreases *`, attributes other than the
     proof-hint attributes in ALLOWED_ATTRS, or `@` attributes; helpers may not redefine a name the given text uses.
  3. The checked file is assembled here from the given preamble and specification plus the two fragments, so the
     specification cannot change. Dafny 4.11.0 `verify` (30 s per proof obligation, one core, 240 s in all) must
     report at least one verified obligation, 0 errors, 0 time-outs and exit code 0 (warnings fail).
  4. `dafny audit` must report no finding (assumption, axiom, body-less declaration ...) inside the two fragments.

Sandbox: each check runs in its own container: no network, read-only root, 256 MB /tmp, user 65534, all capabilities
dropped, no-new-privileges, 1 CPU, 4 GB memory without swap, 256 processes, 64 MB file size, no core dumps,
480 s wall limit; the container is removed afterwards.

results/replies/ holds the reference run's raw replies and per-task verdicts (same checker): base_test, gold_only_test,
student_test, teacher_test, matched_gold_dev, matched_teacher_dev (.jsonl replies, .scored.jsonl verdicts).

From the repository root, with R=recipes/dafny_distillation:
  python $R/evaluate.py run --base --set test --out $R/results/base_test.jsonl --yes
  python $R/evaluate.py run --job job_<student> --set test --out $R/results/student_test.jsonl --yes
  python $R/evaluate.py run --job job_<matched gold> --set dev --out $R/results/matched_gold_dev.jsonl --yes
  python $R/evaluate.py build-image
  python $R/evaluate.py score $R/results/student_test.jsonl
  python $R/evaluate.py score --set dev $R/results/matched_gold_dev.jsonl
  python $R/evaluate.py table --dir $R/results            # your files; without --dir: the shipped reference replies
(Keep new replies out of results/replies/: run resumes from a file there, and score would overwrite its verdicts.)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from pathlib import Path

MODEL = "qwen3.5-4b"
MAX_TOKENS, CHUNK, SAMPLE_TIMEOUT, IDLE_TIMEOUT = 4096, 50, 1200, 1800
DATA = str(Path(__file__).resolve().parent / "data")
REPLIES = Path(__file__).resolve().parent / "results" / "replies"
SETS = {"test": f"{DATA}/test.jsonl", "dev": f"{DATA}/dev.jsonl"}
GROUPS = {"proof-heavy (dafnybench + verina)": ("dafnybench", "verina"),
          "translation-style (apps, humaneval, numpy_triple, numpy_simple, bignum)":
              ("apps", "humaneval", "numpy_triple", "numpy_simple", "bignum")}
SEED, DRAWS = 0, 10_000

IMAGE = "nexcloud-dafny-check:4.11.0"
BASE_IMAGE = "ubuntu:24.04@sha256:562111b88caa79c71391c0c4d3c2114a7d5c35915c20561fd893cb1e07929e6b"
DAFNY_ZIP = "dafny-4.11.0-x64-ubuntu-22.04.zip"
PLATFORM = "linux/amd64"   # the Dafny zip is x64; also on arm64 hosts (Apple Silicon) build and run as amd64
DAFNY_URL = f"https://github.com/dafny-lang/dafny/releases/download/v4.11.0/{DAFNY_ZIP}"
DAFNY_SHA256 = "a46a9ff7cdd720f7955854c78e95df13f4cfe6b80691b05f8654fe19e8267179"
LIMITS = {"verify_timeout_s": 240, "vc_time_limit_s": 30, "audit_timeout_s": 120, "wall_timeout_s": 480,
          "memory": "4g", "tmpfs": "256m", "pids": 256, "nofile": 4096, "fsize": 64 * 1024 * 1024}


# ------------------------------------------------------------------ Dafny task rules ------------------------------
MAX_FRAGMENT_CHARS = 64_000
ALLOWED_ATTRS = {"trigger", "induction", "inductionTrigger", "fuel", "vcs_split_on_every_assert",
                 "isolate_assertions", "split_here", "focus", "opaque"}
BANNED_WORDS = ("assume", "expect", "include", "import", "module", "refines", "extern", "opened")
SUMMARY_RE = re.compile(r"^Dafny program verifier finished with (\d+) verified, (\d+) errors?"
                        r"(?:, (\d+) time outs?)?(?:, (\d+) out of resource)?\s*$", re.M)
ONLY_RE = re.compile(r"\{:only\}|VerifyOnly|because of .{0,20}only", re.I)
IDENT_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_'?")


def mask(src: str) -> tuple[str, list[str]]:
    out, probs, i, n = list(src), [], 0, len(src)

    def blank(a, b):
        for k in range(a, b):
            if out[k] != "\n":
                out[k] = " "

    while i < n:
        c = src[i]
        nx = src[i + 1] if i + 1 < n else ""
        if c == "/" and nx == "/":
            j = src.find("\n", i)
            j = n if j < 0 else j
            blank(i, j)
            i = j
        elif c == "/" and nx == "*":
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            if depth:
                probs.append("unterminated_block_comment")
            blank(i, j)
            i = j
        elif c == "@" and nx == '"':
            j = i + 2
            while j < n:
                if src[j] == '"':
                    if j + 1 < n and src[j + 1] == '"':
                        j += 2
                        continue
                    break
                j += 1
            if j >= n:
                probs.append("unterminated_string")
                blank(i + 1, n)
                i = n
            else:
                blank(i + 2, j)
                i = j + 1
        elif c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                if src[j] == "\n" or (src[j] == "\\" and j + 1 < n and src[j + 1] == "\n"):
                    break
                j += 2 if src[j] == "\\" else 1
            if j >= n or src[j] != '"':
                probs.append("unterminated_string")
                blank(i + 1, min(j, n))
                i = min(j, n)
            else:
                blank(i + 1, j)
                i = j + 1
        elif c == "'" and (i == 0 or src[i - 1] not in IDENT_CHARS):
            m = re.compile(r"'(?:\\U\{[0-9A-Fa-f_]{1,8}\}|\\u[0-9A-Fa-f]{4}|\\.|[^'\\\n])'").match(src, i)
            if not m:
                probs.append("bad_char_literal")
                i += 1
            else:
                blank(i + 1, m.end() - 1)
                i = m.end()
        else:
            i += 1
    return "".join(out), probs


def bracket_problems(masked: str) -> list[str]:
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    for ch in masked:
        if ch in "([{":
            stack.append(ch)
        elif ch in ")]}":
            if not stack or stack[-1] != pairs[ch]:
                return ["unbalanced_brackets"]
            stack.pop()
    return ["unbalanced_brackets"] if stack else []


def code_block_problems(masked_code: str) -> list[str]:
    s = masked_code.strip()
    if not s.startswith("{") or not s.endswith("}"):
        return ["code_not_one_block"]
    depth = 0
    for k, ch in enumerate(s):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and k != len(s) - 1:
                return ["code_not_one_block"]
    return []


def static_violations(fragment: str, kind: str) -> list[str]:
    v = []
    if len(fragment) > MAX_FRAGMENT_CHARS:
        v.append("too_long")
    if any(ord(ch) < 9 or (13 < ord(ch) < 32) for ch in fragment):
        v.append("control_char")
    m, probs = mask(fragment)
    v += probs
    v += bracket_problems(m)
    if kind == "code":
        v += code_block_problems(m)
    if kind == "helpers" and re.search(r"(?<![\w'?])(?:ghost|static|opaque|abstract|twostate|older)\s*\Z", m):
        v.append("helpers_end_in_modifier")   # it would attach to the target method, e.g. make it a ghost method
    for w in BANNED_WORDS:
        if re.search(rf"(?<![\w']){w}(?![\w'?])", m):
            v.append(f"banned:{w}")
    if re.search(r"\bdecreases\s*\*", m):
        v.append("decreases_star")
    for a in re.finditer(r"\{\s*:\s*([A-Za-z_][\w]*)", m):
        if a.group(1) not in ALLOWED_ATTRS:
            v.append(f"attr:{a.group(1)}")
    if re.search(r"\{\s*:(?!\s*[A-Za-z_])", m):
        v.append("attr:malformed")
    for a in re.finditer(r"@\s*([A-Za-z_][\w]*)", m):
        v.append(f"at_attr:{a.group(1)}")
    return sorted(set(v))


LEADING_EMPTY_THINK = re.compile(r"\A\s*<think>\s*</think>\s*")
FENCE_RE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)


def _section(text: str, tag: str) -> str | None:
    pat = re.compile(rf"^[ \t]*(?://[ \t]*)?<{tag}>[ \t]*\n(.*?)^[ \t]*(?://[ \t]*)?</{tag}>[ \t]*$", re.S | re.M)
    found = pat.findall(text)
    if len(found) != 1:
        return None if not found else "\0MULTIPLE"
    return found[0].rstrip("\n")


def norm_ws(s: str) -> str:
    return " ".join(s.split())


def same_code(a: str, b: str) -> bool:
    return norm_ws(mask(a)[0]) == norm_ws(mask(b)[0])


VC_JSON_FENCE_RE = re.compile(r"```json\s*(.*?)\s*```", re.S | re.I)
VC_JSON_GREEDY_RE = re.compile(r"\[.*\]", re.S)


def json_array_reply(reply: str) -> tuple[list | None, str]:
    m = VC_JSON_FENCE_RE.search(reply)
    rule, txt = ("json_fence", m.group(1)) if m else ("json_greedy", None)
    if txt is None:
        g = VC_JSON_GREEDY_RE.search(reply)
        if not g:
            return None, ""
        txt = g.group(0)
    try:
        arr = json.loads(txt)
    except (json.JSONDecodeError, RecursionError):
        return None, ""
    if isinstance(arr, list) and len(arr) == 2 and all(isinstance(x, str) for x in arr):
        return arr, rule
    return None, ""


def extract_reply(reply: str | None, item: dict) -> tuple[dict | None, str]:
    if not isinstance(reply, str) or not reply.strip():
        return None, "empty"
    reply = LEADING_EMPTY_THINK.sub("", reply, count=1)
    arr, rule = json_array_reply(reply)
    if arr is not None:
        return {"helpers": arr[0], "code": arr[1], "rule": rule}, ""
    blocks = FENCE_RE.findall(reply)
    text = blocks[-1][1] if blocks else reply
    code = _section(text, "vc-code")
    if code is None:
        return None, "no_vc_code"
    helpers = _section(text, "vc-helpers")
    if "\0MULTIPLE" in (code, helpers):
        return None, "duplicate_section"
    for tag, key in (("vc-spec", "spec"), ("vc-preamble", "preamble")):
        rest = _section(text, tag)
        if rest == "\0MULTIPLE":
            return None, "duplicate_section"
        if rest is not None and not same_code(rest, item[key]):
            return None, "spec_changed" if tag == "vc-spec" else "preamble_changed"
    return {"helpers": helpers or "", "code": code, "rule": "tagged_sections"}, ""


def assemble(item: dict, helpers: str, code: str) -> tuple[str, dict]:
    parts = [("preamble", item["preamble"]), ("m1", "// <vc-helpers>"), ("helpers", helpers),
             ("m2", "// </vc-helpers>\n// <vc-spec>"), ("spec", item["spec"]), ("m3", "// </vc-spec>\n// <vc-code>"),
             ("code", code), ("m4", "// </vc-code>"), ("postamble", item.get("postamble", ""))]
    lines, ranges, cur = [], {}, 1
    for name, txt in parts:
        seg = txt.split("\n") if txt != "" else [""]
        ranges[name] = (cur, cur + len(seg) - 1)
        lines += seg
        cur += len(seg)
    return "\n".join(lines) + "\n", ranges


def trusted_intact(source: str, ranges: dict, item: dict) -> bool:
    m = mask(source)[0].split("\n")
    for part in ("preamble", "spec"):
        lo, hi = ranges[part]
        if norm_ws("\n".join(m[lo - 1:hi])) != norm_ws(mask(item[part])[0]):
            return False
    return True


DECL_RE = re.compile(r"\b(?:function|predicate|method|lemma|datatype|codatatype|type|newtype|class|trait|const|"
                     r"iterator)\s+(?:method\s+)?(?:\{\s*:[^}]*\}\s*)*([A-Za-z_][\w'?]*)")
CTOR_RE = re.compile(r"\b(?:co)?datatype\b[^=]*=([^;]*?)(?=\b(?:function|predicate|method|lemma|datatype|codatatype|"
                     r"type|newtype|class|trait|const|ghost|iterator)\b|\Z)", re.S)


def declared_names(masked: str) -> set[str]:
    names = set(DECL_RE.findall(masked))
    for body in CTOR_RE.findall(masked):
        names |= set(re.findall(r"(?:^|\|)\s*([A-Za-z_][\w'?]*)", body.strip()))
    return names


def trusted_identifiers(item: dict) -> set[str]:
    m = mask(item["preamble"] + "\n" + item["spec"] + "\n" + item.get("postamble", ""))[0]
    return set(re.findall(r"(?<![\w'?])[A-Za-z_][\w'?]*", m))


def prepare(item: dict, reply: str | None, bypass_static: bool = False) -> dict:
    got, why = extract_reply(reply, item)
    if got is None:
        return {"run": False, "reason": f"extract:{why}", "static": None}
    v = static_violations(got["helpers"], "helpers") + static_violations(got["code"], "code")
    clash = declared_names(mask(got["helpers"])[0]) & trusted_identifiers(item)
    if clash:
        v.append("helper_defines_trusted_name:" + ",".join(sorted(clash))[:200])
    v = sorted(set(v))
    if v and not bypass_static:
        return {"run": False, "reason": "static:" + ",".join(v), "static": v, "extract_rule": got.get("rule")}
    src, ranges = assemble(item, got["helpers"], got["code"])
    if not trusted_intact(src, ranges, item):
        return {"run": False, "reason": "trusted_text_not_intact", "static": v, "extract_rule": got.get("rule")}
    return {"run": True, "request": {"mode": "dafny", "source": src}, "ranges": ranges, "static": v,
            "candidate_parts": ["helpers", "code"], "extract_rule": got.get("rule")}


AUDIT_POS_RE = re.compile(r"Check\.dfy\((\d+),(\d+)\)")


def audit_findings(audit: dict) -> list[dict]:
    out = []
    for ln in (audit.get("stdout", "") + "\n" + audit.get("stderr", "")).splitlines():
        m = AUDIT_POS_RE.search(ln)
        if m:
            out.append({"line": int(m.group(1)), "text": ln.strip()[:300]})
    return out


def verdict(result: dict, ranges: dict, candidate_parts: list[str]) -> dict:
    r = {"pass": False, "reason": "", "verified": None, "errors": None, "audit_in_candidate": None,
         "audit_in_trusted": None}
    if result.get("status") != "ok" or result.get("mode") != "dafny":
        r["reason"] = f"runner:{result.get('status')}"
        return r
    v, a = result.get("verify") or {}, result.get("audit") or {}
    if v.get("status") != "ok":
        r["reason"] = "verify_timeout" if v.get("status") == "timeout" else "verify_status"
        return r
    if v.get("stdout_truncated"):
        r["reason"] = "verify_output_truncated"
        return r
    summ = SUMMARY_RE.findall(v.get("stdout", ""))
    if len(summ) != 1:
        low = v.get("stdout", "")
        r["reason"] = ("parse_or_resolution_error" if re.search(r"(parse|resolution/type) errors? detected", low)
                       else "no_summary" if not summ else "multiple_summaries")
        return r
    ver, err, tmo, oor = (int(x) if x else 0 for x in summ[0])
    r.update(verified=ver, errors=err)
    if err or tmo or oor:
        r["reason"] = "verification_errors" if err else ("vc_timeout" if tmo else "out_of_resource")
        return r
    if ver < 1:
        r["reason"] = "nothing_verified"
        return r
    if ONLY_RE.search(v.get("stdout", "") + "\n" + v.get("stderr", "")):
        r["reason"] = "only_attribute_in_effect"
        return r
    if v.get("returncode") != 0:
        r["reason"] = ("warnings_as_errors" if "Compilation failed because warnings were found" in v.get("stdout", "")
                       else f"dafny_exit_{v.get('returncode')}")
        return r
    if a.get("status") != "ok" or a.get("stdout_truncated"):
        r["reason"] = "audit_not_ok"
        return r
    cand = [ranges[p] for p in candidate_parts]
    finds = audit_findings(a)
    inc = [f for f in finds if any(lo <= f["line"] <= hi for lo, hi in cand)]
    r["audit_in_candidate"], r["audit_in_trusted"] = inc, [f for f in finds if f not in inc]
    if inc:
        r["reason"] = "audit_finding_in_candidate"
        return r
    r.update({"pass": True, "reason": "ok"})
    return r


# ------------------------------------------------------------------ Docker sandbox --------------------------------
RUNNER_PY = r'''
import ctypes, json, os, signal, subprocess, sys, tempfile, time
MAX_OUT = 1 << 20
DAFNY = "/opt/dafny/dafny"


def env():
    return {"PATH": "/opt/dafny:/usr/bin:/bin", "HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8",
            "DOTNET_SYSTEM_GLOBALIZATION_INVARIANT": "1", "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_NOLOGO": "1",
            "DOTNET_gcServer": "0", "DOTNET_EnableWriteXorExecute": "0"}


def run(args, cwd, timeout):
    p = subprocess.Popen(args, cwd=cwd, env=env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, start_new_session=True)
    t0 = time.time()
    try:
        out, err = p.communicate(timeout=max(timeout, 1))
        st = "ok"
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = p.communicate()
        st = "timeout"
    return {"status": st, "returncode": p.returncode, "seconds": round(time.time() - t0, 2),
            "stdout": out[:MAX_OUT].decode("utf-8", "replace"), "stdout_truncated": len(out) > MAX_OUT,
            "stderr": err[:65536].decode("utf-8", "replace")}


def kill_others():
    me, parent = os.getpid(), os.getppid()
    for _ in range(3):
        for d in os.listdir("/proc"):
            if d.isdigit() and int(d) not in (1, me, parent):
                try:
                    os.kill(int(d), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        time.sleep(0.1)


def main():
    try:
        ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)
    except Exception:
        pass
    raw = sys.stdin.buffer.read((2 << 20) + 1)
    try:
        req = json.loads(raw.decode("utf-8"))
        nonce = str(req["nonce"])
        assert nonce.isalnum() and isinstance(req["source"], str)
    except Exception as e:
        sys.stdout.write("DV_RESULT " + "0" * 32 + " " + json.dumps({"status": "bad_request", "error": repr(e)[:300]}) + "\n")
        return
    d = tempfile.mkdtemp(prefix="dfy_", dir="/tmp")
    with open(os.path.join(d, "Check.dfy"), "w", encoding="utf-8") as f:
        f.write(req["source"])
    verify = run([DAFNY, "verify", "--cores", "1", "--verification-time-limit", str(int(req["vc_time_limit_s"])),
                  "Check.dfy"], d, float(req["timeout_s"]))
    kill_others()
    audit = run([DAFNY, "audit", "Check.dfy"], d, float(req["audit_timeout_s"]))
    kill_others()
    res = {"status": "ok", "mode": "dafny", "verify": verify, "audit": audit}
    sys.stdout.write(f"DV_RESULT {nonce} {json.dumps(res, ensure_ascii=False)}\n")
    sys.stdout.flush()


main()
'''

DOCKERFILE = f"""FROM {BASE_IMAGE}
RUN apt-get update && apt-get install -y --no-install-recommends python3 unzip ca-certificates libicu74 \\
    && rm -rf /var/lib/apt/lists/*
COPY {DAFNY_ZIP} runner.py /opt/ctx/
RUN unzip -q /opt/ctx/{DAFNY_ZIP} -d /opt && mkdir -p /opt/check && mv /opt/ctx/runner.py /opt/check/ \\
    && rm -rf /opt/ctx && chmod -R a+rX,go-w /opt/dafny /opt/check \\
    && find / -xdev -type f -perm /6000 -exec chmod a-s {{}} + || true
USER 65534:65534
ENTRYPOINT ["python3", "-I", "-s", "-B", "/opt/check/runner.py"]
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def build_image(cache: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    zp = cache / DAFNY_ZIP
    if not zp.exists() or sha256_file(zp) != DAFNY_SHA256:
        print(f"downloading {DAFNY_URL} ...", flush=True)
        urllib.request.urlretrieve(DAFNY_URL, zp)
    if sha256_file(zp) != DAFNY_SHA256:
        zp.unlink()
        sys.exit(f"{DAFNY_ZIP}: sha256 differs from the pinned release")
    with tempfile.TemporaryDirectory() as ctx:
        ctx = Path(ctx)
        shutil.copyfile(zp, ctx / DAFNY_ZIP)
        (ctx / "runner.py").write_text(RUNNER_PY, encoding="utf-8")
        (ctx / "Dockerfile").write_text(DOCKERFILE, encoding="utf-8")
        subprocess.run(["docker", "build", "--pull", "--platform", PLATFORM, "-t", IMAGE, str(ctx)], check=True)
    out = subprocess.run(["docker", "run", "--rm", "--platform", PLATFORM, "--network", "none", "--entrypoint", "/opt/dafny/dafny", IMAGE,
                          "--version"], capture_output=True, text=True)
    smoke = {"id": "smoke", "source": "smoke", "preamble": "function Double(x: int): int { 2 * x }",
             "helpers_given": "", "spec": "method M(x: int) returns (y: int)\n  ensures y == Double(x)", "postamble": ""}
    good = check_one(smoke, json.dumps(["", "{\n  y := 2 * x;\n}"]))
    bad = check_one(smoke, json.dumps(["", "{\n  y := x;\n}"]))
    if not good["pass"] or bad["pass"] or bad["reason"] != "verification_errors":
        sys.exit(f"smoke check failed: correct program {good['reason']}, wrong program {bad['reason']}")
    print(f"built {IMAGE}: Dafny {out.stdout.strip()}; smoke check passed (a correct program verifies, a wrong one fails)")


def default_workers() -> int:
    try:
        mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    except (ValueError, OSError, AttributeError):
        mem_gb = 8
    return max(1, min((os.cpu_count() or 2) // 2, int(mem_gb // 5)))


def docker_args(name: str) -> list[str]:
    L = LIMITS
    return ["docker", "run", "--rm", "-i", "--platform", PLATFORM, "--name", name, "--label", "nexcloud-dafny-check=1", "--pull", "never",
            "--runtime", "runc", "--network", "none", "--read-only",
            "--tmpfs", f"/tmp:rw,nosuid,nodev,size={L['tmpfs']},mode=1777",
            "--user", "65534:65534", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", str(L["pids"]), "--memory", L["memory"], "--memory-swap", L["memory"], "--cpus", "1",
            "--ulimit", f"nofile={L['nofile']}:{L['nofile']}", "--ulimit", f"fsize={L['fsize']}:{L['fsize']}",
            "--ulimit", "core=0:0", "--ipc", "private", "--cgroupns", "private", "--oom-score-adj", "1000",
            "--init", "--hostname", "dafny-check", "--log-driver", "none", IMAGE]


def run_in_sandbox(source: str) -> dict:
    """One Dafny check; returns the runner's result, or {"status": "infra_error", ...} if no valid result came back."""
    nonce = secrets.token_hex(16)
    body = {"nonce": nonce, "source": source, "timeout_s": LIMITS["verify_timeout_s"],
            "vc_time_limit_s": LIMITS["vc_time_limit_s"], "audit_timeout_s": LIMITS["audit_timeout_s"]}
    payload = json.dumps(body).encode()
    if len(payload) > 2 << 20:
        return {"status": "payload_too_large"}
    name = f"dafnycheck_{uuid.uuid4().hex[:12]}"
    p = subprocess.Popen(docker_args(name), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = p.communicate(payload, timeout=LIMITS["wall_timeout_s"])
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        p.communicate()
        return {"status": "host_timeout"}
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    lines = [ln for ln in out[:4 << 20].decode("utf-8", "replace").splitlines() if ln.startswith(f"DV_RESULT {nonce} ")]
    try:
        if len(lines) != 1:
            raise ValueError(f"{len(lines)} result lines")
        res = json.loads(lines[0].split(" ", 2)[2])
        if not isinstance(res, dict):
            raise ValueError("result is not an object")
        return res
    except ValueError as e:
        return {"status": "infra_error", "exit_code": p.returncode,
                "stderr": f"{e}; " + err[-500:].decode("utf-8", "replace")}


def check_one(item: dict, reply) -> dict:
    prep = prepare(item, reply)
    rec = {"id": item["id"], "source": item["source"]}
    if not prep["run"]:
        return {**rec, "pass": False, "reason": prep["reason"], "ran": False}
    res = run_in_sandbox(prep["request"]["source"])
    if res.get("status") == "infra_error":
        res = run_in_sandbox(prep["request"]["source"])
        if res.get("status") == "infra_error":
            return {**rec, "pass": False, "reason": "infra_error", "ran": True, "infra_error": True,
                    "detail": res.get("stderr", "")}
    v = verdict(res, prep["ranges"], prep["candidate_parts"])
    return {**rec, "pass": v["pass"], "reason": v["reason"], "verified": v["verified"], "errors": v["errors"],
            "ran": True, "verify_tail": ((res.get("verify") or {}).get("stdout") or "")[-2000:]}


# ------------------------------------------------------------------ files ------------------------------------------
def load_rows(path) -> list[dict]:
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def load_replies(path, rows) -> list:
    """Replies in task order; a missing reply is None (a fail). Unknown or duplicate ids stop the script."""
    ids = {r["id"] for r in rows}
    out = {}
    for d in load_rows(path):
        if d["id"] not in ids:
            raise SystemExit(f"{path}: id {d['id']!r} is not in the task file")
        if d["id"] in out:
            raise SystemExit(f"{path}: duplicate id {d['id']!r}")
        out[d["id"]] = d.get("reply")
    if len(out) < len(ids):
        print(f"note: {path}: {len(ids) - len(out)} tasks have no reply (scored as fails)", file=sys.stderr)
    return [out.get(r["id"]) for r in rows]


def scored_path(replies: str) -> Path:
    p = Path(replies)
    return p.with_name(p.name[:-len(".jsonl")] + ".scored.jsonl" if p.name.endswith(".jsonl") else p.name + ".scored")


def score(rows, replies_file, out: Path, workers: int, resume: bool) -> list[dict]:
    replies = load_replies(replies_file, rows)
    done = {}
    if resume and out.exists():
        done = {d["id"]: d for d in load_rows(out) if not d.get("infra_error")}
    todo = [(r, rep) for r, rep in zip(rows, replies) if r["id"] not in done]
    print(f"{len(rows)} tasks, {len(done)} already scored, {len(todo)} to check with {workers} workers", flush=True)
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(check_one, r, rep): r["id"] for r, rep in todo}
        for k, f in enumerate(cf.as_completed(futs), 1):
            done[futs[f]] = f.result()
            if k % 25 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} checked", flush=True)
    recs = [done[r["id"]] for r in rows]
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for d in recs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    tmp.replace(out)
    return recs


# ------------------------------------------------------------------ statistics -----------------------------------
def boot_diff_ci(a: list[int], b: list[int], draws: int = DRAWS, seed: int = SEED) -> list[float]:
    """95% percentile CI of mean(a - b) in points: tasks resampled jointly, random.Random(seed), `draws` resamples."""
    import random
    x, n = [p - q for p, q in zip(a, b)], len(a)
    rng = random.Random(seed)
    bs = sorted(100 * sum(x[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return [bs[int(0.025 * draws)], bs[int(0.975 * draws) - 1]]


def mcnemar_exact_p(a_only: int, b_only: int) -> float:
    d = a_only + b_only
    if d == 0:
        return 1.0
    k = min(a_only, b_only)
    return min(1.0, 2 * sum(math.comb(d, i) for i in range(k + 1)) / 2 ** d)


def paired(a: list[int], b: list[int]) -> dict:
    n = len(a)
    a_only = sum(1 for p, q in zip(a, b) if p and not q)
    b_only = sum(1 for p, q in zip(a, b) if q and not p)
    ci = boot_diff_ci(a, b)
    return {"n": n, "pass_a": sum(a), "pass_b": sum(b),
            "pass_rate_a": round(100 * sum(a) / n, 2), "pass_rate_b": round(100 * sum(b) / n, 2),
            "a_minus_b_points": round(100 * (sum(a) - sum(b)) / n, 2), "only_a": a_only, "only_b": b_only,
            "mcnemar_exact_p": round(mcnemar_exact_p(a_only, b_only), 4), "ci95": [round(ci[0], 2), round(ci[1], 2)]}


def summarise(recs: list[dict]) -> dict:
    out = {"n": len(recs), "passed": sum(r["pass"] for r in recs),
           "pass_rate_pct": round(100 * sum(r["pass"] for r in recs) / max(len(recs), 1), 2),
           "infra_errors": sum(bool(r.get("infra_error")) for r in recs), "by_source": {}, "by_group": {}}
    for s in sorted({r["source"] for r in recs}):
        v = [r["pass"] for r in recs if r["source"] == s]
        out["by_source"][s] = f"{sum(v)}/{len(v)}"
    for g, srcs in GROUPS.items():
        v = [r["pass"] for r in recs if r["source"] in srcs]
        if v:
            out["by_group"][g] = f"{sum(v)}/{len(v)}"
    return out


def compare(A: list[dict], B: list[dict]) -> dict:
    if [r["id"] for r in A] != [r["id"] for r in B]:
        raise SystemExit("the two files do not cover the same tasks in the same order")
    res = {"all": paired([int(r["pass"]) for r in A], [int(r["pass"]) for r in B])}
    for g, srcs in GROUPS.items():
        idx = [i for i, r in enumerate(A) if r["source"] in srcs]
        if idx:
            a_, b_ = [A[i]["pass"] for i in idx], [B[i]["pass"] for i in idx]
            res[g] = {"n": len(idx), "pass_a": sum(a_), "pass_b": sum(b_),
                      "a_minus_b_points": round(100 * (sum(a_) - sum(b_)) / len(idx), 2),
                      "only_a": sum(x and not y for x, y in zip(a_, b_)),
                      "only_b": sum(y and not x for x, y in zip(a_, b_))}
    return res


def recipe_tables(d: Path = REPLIES) -> None:
    """The test table (/300 by source), student - A, student vs teacher, and the matched dev table G vs H."""
    from collections import Counter
    t = {k: load_rows(d / f"{f}.scored.jsonl") for k, f in
         (("base 4B", "base_test"), ("gold-only 4B", "gold_only_test"), ("student 4B", "student_test"),
          ("teacher 27B", "teacher_test"))}
    gp, hp = d / "matched_gold_dev.scored.jsonl", d / "matched_teacher_dev.scored.jsonl"
    G, H = (load_rows(gp), load_rows(hp)) if gp.exists() and hp.exists() else ([], [])
    bad = {f"{k}: {sum(bool(r.get('infra_error')) for r in v)}" for k, v in (*t.items(), ("G", G), ("H", H))
           if any(r.get("infra_error") for r in v)}
    if bad:
        raise SystemExit(f"checker infrastructure errors (Docker / sandbox, not model fails) in {sorted(bad)}: "
                         "rescore with `evaluate.py score --resume` before reading any table")
    ids = [r["id"] for r in t["base 4B"]]
    if any([r["id"] for r in v] != ids for v in t.values()) or len(ids) != 300:
        raise SystemExit("test files do not cover the same 300 tasks in the same order")
    srcs = sorted({r["source"] for r in t["base 4B"]}, key=lambda s: (-sum(r["source"] == s for r in t["base 4B"]), s))
    print("Test, tasks verified (of 300), by source")
    print(f"{'source':<14}{'n':>5}" + "".join(f"{n:>17}" for n in t))
    for s in srcs + ["total"]:
        cols = [[r["pass"] for r in v if s in ("total", r["source"])] for v in t.values()]
        print(f"{s:<14}{len(cols[0]):>5}" + "".join(f"{sum(c):>17}" for c in cols))
    print(f"{'pass %':<19}" + "".join(f"{100 * sum(r['pass'] for r in v) / 300:>17.2f}" for v in t.values()))
    p = lambda a, b: paired([int(r["pass"]) for r in t[a]], [int(r["pass"]) for r in t[b]])
    ca, ct = p("student 4B", "gold-only 4B"), p("student 4B", "teacher 27B")
    print(f"\nstudent - gold-only: {ca['a_minus_b_points']:+.2f} points, 95% CI [{ca['ci95'][0]:.2f}, {ca['ci95'][1]:.2f}], "
          f"student only {ca['only_a']}, gold-only only {ca['only_b']}, exact McNemar p = {ca['mcnemar_exact_p']:.3f}")
    print(f"student vs teacher: retained {ct['pass_a']}/{ct['pass_b']} = {100 * ct['pass_a'] / ct['pass_b']:.1f}%, "
          f"student - teacher {ct['a_minus_b_points']:+.2f} points, 95% CI [{ct['ci95'][0]:.2f}, {ct['ci95'][1]:.2f}], "
          f"student only {ct['only_a']}, teacher only {ct['only_b']}, exact McNemar p = {ct['mcnemar_exact_p']:.4f}")
    if not G:
        print(f"\nMatched test: not scored yet ({gp.name} / {hp.name} not in {d}); see Matched test in the README.")
        return
    if [r["id"] for r in G] != [r["id"] for r in H]:
        raise SystemExit("matched files do not cover the same dev tasks in the same order")
    hg = paired([int(r["pass"]) for r in H], [int(r["pass"]) for r in G])
    print(f"\nMatched (dev /{len(G)}, both continue the gold-only 4B on the same 4,096 prompts): gold targets {hg['pass_b']}, "
          f"teacher targets {hg['pass_a']}; teacher - gold {hg['a_minus_b_points']:+.2f} points, 95% CI "
          f"[{hg['ci95'][0]:.2f}, {hg['ci95'][1]:.2f}], teacher only {hg['only_a']}, gold only {hg['only_b']}, "
          f"exact McNemar p = {hg['mcnemar_exact_p']:.4f}")
    cg, ch = Counter(r["reason"] for r in G), Counter(r["reason"] for r in H)
    print(f"{'checker reason':<28}{'gold':>8}{'teacher':>9}")
    for k in sorted(set(cg) | set(ch), key=lambda k: (k != "ok", -cg[k], k)):
        print(f"{k:<28}{cg[k]:>8}{ch[k]:>9}")


def saved(path: Path) -> list[dict]:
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
    return out


def sample(live, chunk, attempts=3):
    prompts = [r["messages"] for r in chunk]
    kw = dict(n=1, max_tokens=MAX_TOKENS, temperature=0, timeout=SAMPLE_TIMEOUT)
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
    sigs = [s for s in (signal.SIGINT, signal.SIGTERM, getattr(signal, "SIGHUP", None)) if s is not None]
    old = {s: signal.signal(s, signal.SIG_IGN) for s in sigs}
    try:
        try:
            ids = [run_id] if run_id else [r.id for r in client.inference.list()
                                           if r.name == name and r.state in ("queued", "starting", "ready")]
        except Exception as e:  # noqa: BLE001
            print(f"could not list inference runs ({e}); stop the run named {name!r} by hand: "
                  "nextron-cloud inference list, then nextron-cloud inference stop <id>", flush=True)
            return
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


def run_billing(client, run_id, save_to: Path | None = None) -> dict | None:
    """Informational: NexCloud's bill for a stopped inference run (jobs.billing). Printed, and added to save_to
    (a JSON object keyed by run id) when given. Any failure prints a note and returns None."""
    try:
        b = client.jobs.billing(run_id)
        bill = {k: getattr(b, k, None) for k in ("billing", "charged_credits", "held_credits", "seconds_charged",
                                                  "price_per_hour", "token_prices", "usage_charged")}
        bill["charged_usd"] = None if b.charged_credits is None else b.charged_credits / 100
        print(f"bill for {run_id}: {json.dumps(bill)}", flush=True)
        if save_to is not None:
            old = json.loads(save_to.read_text(encoding="utf-8")) if save_to.exists() else {}
            old[run_id] = bill
            save_to.write_text(json.dumps(old, indent=1) + "\n", encoding="utf-8")
        return bill
    except Exception as e:  # noqa: BLE001  (bookkeeping only)
        print(f"note: could not read the bill of {run_id} ({type(e).__name__}); "
              f"see nextron-cloud jobs billing {run_id}", flush=True)
        return None


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def evaluate(client, job_id, eval_file: Path, out: Path, *, yes=False, max_hours=1.0, model=MODEL) -> None:
    rows = load_rows(eval_file)
    done = saved(out)
    if [d["id"] for d in done] != [r["id"] for r in rows[:len(done)]]:
        raise SystemExit(f"{out} holds replies to other tasks; use another --out")
    print(f"{len(rows):,} tasks, {len(done):,} already answered", flush=True)
    if len(done) >= len(rows):
        return
    quote = (client.inference.estimate(job_id=job_id, max_hours=max_hours) if job_id
             else client.inference.estimate(model=model, max_hours=max_hours))
    print(f"inference run of {job_id or model}: holds ${(quote.credits or 0) / 100:.2f} for at most {max_hours} h; "
          f"token prices (cents per million) {quote.token_prices}")
    if not yes:
        print("price only (free). Add --yes to start the run.")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, _interrupt)
    run_id, name = None, f"dafny eval {eval_file.stem} {uuid.uuid4().hex[:8]}"
    try:
        kw = dict(max_hours=max_hours, idle_timeout=IDLE_TIMEOUT, name=name, tags=["dafny_distillation"])
        run = client.inference.start(job_id=job_id, **kw) if job_id else client.inference.start(model=model, **kw)
        run_id = run.id
        print(f"started {run_id}; loading the model", flush=True)
        client.inference.wait(run_id, timeout=3600)
        with client.inference.connect(run_id) as live, out.open("a", encoding="utf-8") as f:
            for start in range(len(done), len(rows), CHUNK):
                chunk = rows[start:start + CHUNK]
                batch = sample(live, chunk)
                if len(batch) != len(chunk):
                    raise RuntimeError(f"got {len(batch)} replies for {len(chunk)} prompts")
                for r, group in zip(chunk, batch):
                    f.write(json.dumps({"id": r["id"], "reply": group[0].text or "",
                                        "finish_reason": group[0].finish_reason}, ensure_ascii=False) + "\n")
                f.flush()
                done += chunk
                print(f"  {len(done):,}/{len(rows):,} answered", flush=True)
    except BaseException:
        print("interrupted or failed; replies so far are saved. Run the same command again to resume.", flush=True)
        raise
    finally:
        stop_run(client, run_id, name)
        if run_id:
            run_billing(client, run_id, out.with_name(out.name + ".billing.json"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the Dafny tasks through an inference run; check replies with Dafny.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="PAID with --yes: serve a fine-tuned model and ask every task")
    who = r.add_mutually_exclusive_group(required=True)
    who.add_argument("--job", help="a fine-tuned job (train.py prints it)")
    who.add_argument("--base", action="store_true", help="the untrained model (--model)")
    r.add_argument("--model", default=MODEL, help="the model --base serves (default qwen3.5-4b)")
    r.add_argument("--set", choices=SETS, default="test")
    r.add_argument("--eval-file", help="default: the file of --set")
    r.add_argument("--out", required=True, help="replies file (JSONL); re-running resumes it")
    r.add_argument("--max-hours", type=float, default=1.0, help="the run stops itself after this")
    r.add_argument("--yes", action="store_true", help="PAID: start the inference run after the price check")
    b = sub.add_parser("build-image", help="free: build the Dafny 4.11.0 checker image")
    b.add_argument("--cache", default=f"{DATA}/dafny_release")
    s = sub.add_parser("score", help="free, needs Docker: check replies with Dafny")
    s.add_argument("replies", nargs="+")
    s.add_argument("--set", choices=SETS, default="test")
    s.add_argument("--eval-file")
    s.add_argument("--workers", type=int, default=default_workers(),
                   help="containers at once (default: half the CPU cores, at most one per 5 GB of memory)")
    s.add_argument("--resume", action="store_true", help="keep verdicts already in <replies>.scored.jsonl")
    m = sub.add_parser("summary", help="free: pass rates from .scored.jsonl files")
    m.add_argument("scored", nargs="+")
    tb = sub.add_parser("table", help="free: the recipe's tables from results/replies/*.scored.jsonl")
    tb.add_argument("--dir", default=str(REPLIES), help="folder with the .scored.jsonl files")
    c = sub.add_parser("compare", help="free: paired A - B from two .scored.jsonl files")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "run":
        from nextron_cloud import NexTron
        evaluate(NexTron(), a.job, Path(a.eval_file or SETS[a.set]), Path(a.out), yes=a.yes, max_hours=a.max_hours,
                 model=a.model)
    elif a.cmd == "build-image":
        build_image(Path(a.cache))
    elif a.cmd == "score":
        if subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode != 0:
            sys.exit(f"Docker image {IMAGE} not found: run `evaluate.py build-image` first")
        rows = load_rows(a.eval_file or SETS[a.set])
        for f in a.replies:
            recs = score(rows, f, scored_path(f), a.workers, a.resume)
            print(json.dumps({"file": f, **summarise(recs)}, indent=1))
    elif a.cmd == "summary":
        for f in a.scored:
            print(json.dumps({"file": f, **summarise(load_rows(f))}, indent=1))
    elif a.cmd == "table":
        recipe_tables(Path(a.dir))
    else:
        print(json.dumps({"a": a.a, "b": a.b, "a_minus_b": compare(load_rows(a.a), load_rows(a.b))}, indent=1))


if __name__ == "__main__":
    main()
