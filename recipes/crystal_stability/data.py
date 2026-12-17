"""Build the crystal-stability data from Alexandria (PBE, 3D): training, validation, dev and test JSONL files.

Free and local: no NexCloud call. The only network use is the download of 30 parquet files from Hugging Face at a
pinned revision.

What it does
1. Downloads the 30 parquet files of atom-int-team/alexandria @ 32c5cbbf (4.93 GB) into <out>/raw/ and keeps each only
   if its sha256 matches. (--raw uses copies you already have; the same check applies.) The files are read with pyarrow;
   the structure column is parsed as JSON.
2. Keeps every entry with at most 60 sites (5,028,800 of 5,068,744) and writes its prompt: formula, lattice
   parameters, each site's element and fractional coordinates, the task and the answer format. The answer is
   "ANSWER: <energy above hull in eV/atom, 3 decimals>".
3. Splits by reduced formula, so a test formula never occurs in training:
   test   5,000 entries (2,934 formulas); dev 2,000 entries (1,182 formulas); whole formulas in a seeded order.
   The 200 formulas in RESERVED below (1,134 entries) are in no split.
   train  the other 5,020,666 entries, shuffled (seeded); the training files are prefixes of this order.
   val    the first 1,000 dev entries: the validation-loss set of the training jobs.

Output (in --out):
  sft_train_1p5m.jsonl, sft_val_1k.jsonl    upload these (train.py does)
  sft_train_100k.jsonl                      for the learning-rate sweep
  dev_eval.jsonl, test.jsonl                evaluation files (id, rformula, messages, target, answer); never upload
  stats.json                                counts and the sha256 of every file
Disk: about 6.2 GB (the 4.93 GB of parquet files are kept in raw/). Memory: about 10 GB. Time: the download, then
a few minutes on 8 cores.

Run from the repository root (--out defaults to recipes/crystal_stability/data):
  python recipes/crystal_stability/data.py
With the pinned packages every file is byte-identical to the one behind README.md; stats.json says whether it matches.

Licences: see README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
import urllib.request
from multiprocessing import Pool
from pathlib import Path

HF_REPO, REVISION = "atom-int-team/alexandria", "32c5cbbf0e3144c0cde738fbe19ba0777208c3e1"
SHARDS = {                                            # train-<k>-of-00030.parquet: (bytes, sha256)
    "00000": (137463972, "16e046bae07174a6c054009cf676de5ea7a00c77da488fad0ac4fb0b67415a56"),
    "00001": (126827710, "cc26ae6c37ffaaa8066c89688adec2eb6f5341a6413b036fb7193ed33ddd6526"),
    "00002": (172036096, "9636104dfb6d6782065872e7db91f7f65f3df5b57a5d3a666f092d84819d1a31"),
    "00003": (169498407, "7c007cbdee1d9adb2d886d55f3df0c00dff4dc81d7f65e92b173066fc59b2390"),
    "00004": (196843100, "8456d1e96203280104ed2464ee3ca9d63fa1ccf00de5d0539db6c567c19851ec"),
    "00005": (177623613, "32e3b29fa36065451400049c84e329e8fe3066457f34d2ccce8c49fae2eb8cd8"),
    "00006": (160058782, "516039d1009717979c30a2066c92f5e62b1aa30584c54a775c7474da96a26aa2"),
    "00007": (136365871, "3ca623651967a76c878606dd7eaea21f3fe8227c90613b88ea4a547282653a51"),
    "00008": (169867452, "709ab7000982f434229f66b167c630874763f5aa8fe5359b917681c33d565027"),
    "00009": (164780273, "2d29e13c0ac1658f2852b1634258d3c922c9518b65feda998a73392bf068fba0"),
    "00010": (167810795, "e53b0281f2417772bff68ca37d039b5b44ff39f0d32266ae95ce8b2623f843b1"),
    "00011": (162358687, "29699d30bdcf1e9e66ac08ce6176f646a623f5d3decc1476bed20d8568ce8916"),
    "00012": (166784519, "338533981ca0f3dfa25c9e8e0293fcae561a905663af0ac8d30cc8a9e5bcf9e8"),
    "00013": (174237085, "ce26b011dd978626fae8cc0ef33c9e5fc9a79d9ee35e5dedd5971d706e3e274e"),
    "00014": (196871075, "17aaa715edbe9dbb62c6be0d52f4dc7c7a4bc4b2f558f524a17f3bebcb2f3bb9"),
    "00015": (157077892, "a7f0532ebd134d867704b1d5b8913a004fe06cd887440affdce1cd24f651ffe7"),
    "00016": (132900815, "f4ae1b645d3eba65d150e0c417cf478b429911c36b41221b691e8b1316e46595"),
    "00017": (174534955, "a69ca84799a50c7b1651888d46be7260c4d701a48340076c61e9bef1c74f1b79"),
    "00018": (178122122, "68ba67102e1e61f0749bac33355d3a4b8211eb28eb5346c841b2c935c49f5cd6"),
    "00019": (158818655, "539f401b824e99a434115e7da7d96d4ab37d30bb31c05c56786eda87cafbaaba"),
    "00020": (154027761, "6ae33cc2f9bdadefd67fb58fdbd35dad096dd279bdece8318cbbb61383ef3aa4"),
    "00021": (154488558, "265300c1c6524d34b26bd0a54c06ebdeb980c0eee68b67a9a25f8bca22d4d052"),
    "00022": (154548151, "c1e257663e672b48dff5a61e20b449d0977729374fe76f6a109e7f7d009b9d88"),
    "00023": (163612477, "4234bb942accebffcf083edc7166730fe89309aef9cd1c081e34fa47a6850bc0"),
    "00024": (156930164, "8ec30527ec2519578176043bc590bbb110eede23ce33b0b644f02231f4dd19bd"),
    "00025": (183643353, "63b2c317b4d7a99ea334ff4db699becf0be8d5f7648c8bd09e1297b1f1740099"),
    "00026": (187866727, "0c0b38874beae5331f7db3a9a30d5863b62f9b3d9c2e3d88201a47471b2cd399"),
    "00027": (160558783, "6edfc86f81b89c14dc8841653c3315f2a4a09d51274f7c3b3a734671f811ef38"),
    "00028": (159977077, "0615c7ec640b6d52ef1d91887a27a3f3c8d3aceeb99297289a82fb3e42f75781"),
    "00029": (170581883, "75735396fceb8dd08f4195bd8a5d573138e13e7a804f58bdd8848c5a0b7fc6e9"),
}
RESERVED = set("""
    Ac2AgLi3Pd12 Ac3La2Ni2 Ac4Dy3PmSe8 Ac5In6Pm AcCe2Pr AcClO2Pb AcSe3 Ag2BeRb2 Ag2Cl6Cs2Y AgAs2Sn2 AgCaGa2Ni
    AgDy2Rh AgGaInZr Al2BrSb Al2BrTe Al2CaTe Al2NiTaZn AlCd2Hg AlCsGe3H2MnO12Zn2 AlGe2Pd4Pr AlK2Rh AlRuZn2 As2CoNp
    As2LiOs AsBiPm2 AsCr2Sb AsCuSe2Si AsGdS AsP2Rh AsSm5Te4 AsTiZr Au3BaSi Au3Cs4F12 Au3Ga2K2 Au3Na2Zn6 Au3TbTh
    Au5CuZn AuCd2Pt7 AuCeZn AuCu2Tm4 AuHgPb2 AuKPbS2 AuPb6Tl2 B6BiC6Zn BCFe2Sm BGa3P BaBi4Tl BaCaN2V BaI3Li
    BaO12Sc4Sn3 BaO8PuTl2 BaPdSr3 Be2InMg Be3LiTe Be4IrPt3Y2 BeBiReTa2 BeCdP Bi5H2Pu4 Bi6HoTh3Y2 BiCCe4Sb BiEr6Ru
    BiEu2Sb BiH12In7 BiHPb BiOP Br4F2Os Br6Cs2SeTi BrMoTc2 C2N6Pm2Rb CLu4Tb2 CPbZr3 CaCd2In CaCl2CoP CaCl2FP
    CaCo2Sn2 CaCuIrPr CaCuRh CaKLiPt2 CaLa2NbO6 Cd2Cl7Tl3 Cd3OTe Cd6ErSm Cd6LaSm Cd8La2Sm CdCe2Eu CdCl6LiPd
    Ce2DyGe2Pt7 Ce2SbTh Ce3LaSe6 Ce3Sn Ce5Ga3Sn Ce6In2La CeTe4Y2 Cl2GeOs Cl6CoRbTb Cl6RbTe2Y3 Co2HoTb Co3Cr2Ni2
    CoCuSb2 Cr2FeNi Cr2PbTc CrSn3Zn CsMgSeTc CuFe2Sc CuFe6Tm CuHfPSi CuI2 CuPaPt6 Dy2Fe4Si9 Dy2MgPrSm2 Dy2YZn3
    Dy4IS5 DyLiTc Er2Pr2Y5 Er3PrS6Tb2 Er6LiTe8 ErMgPr2Te5 ErTb3Tc F5LiMn2 FHgN2Sc FeLi2Mo FePt2Rh3 Ga12GeTh2
    GaGdLaTb GaH4Rb2 GaNbPt GeIn2Na2S6 GeLi2Mg GeNiZn3 GePm2Tm2 GePm4Tl3 H3SnZn HHf5Si2 HSrY2 HTaZn HTe2Tl HfIrPtTm
    Hg4MoOs HgIr HgTc Ho2Sc2Tb7 I2RbSbTe I2S2SbTl2 I6MgNaSm I8LiPm2Rb IRe2Rh2 In2LiMoP In4KZn InIr2Pm InMnTe3Tl
    InNd2Sm8 InRb Ir2Nd7Te2 IrLaSi2 IrMgMnNi2 K2Np3Se6 K4Pr La2PtSc La4Tl2Y LaMg LaMn2Tc Li2NdS4Sm Li8O6V LiNdPd2
    LiPt2Tc LiPtRh2 Mg4Ru4Sm5 MgSe2Zn MoReW2 N3ScV2 N8Na4NbU3 NSe2Zr2 Na8Ni2Pt NaO8Os2Pb Nb2Ru4Ta Nd2PrTh2 Nd6ScTm12
    Nd7PrTl5 NdRhS NiPtSn2 NiRb3S8Ti3 NiRhTiTm NiW2Zn O12PbSr4Ti3 O6Pa3PdS2 OPdRe2Sr Os3SSb Os4TcTl OsTh P2SScZn
    PPtTa2 Pa2Pm2Rh5Tb PbScSi2 Pd5RhY3 Pm6Pr8Tb Pt2Si2Ti ScTa2Zn Si4Sm5 Te2Zn Y4Zn3
""".split())
SEED = "materials_stability_alexandria:2026-11-28"
MAX_SITES, N_TEST, N_DEV, N_VAL = 60, 5_000, 2_000, 1_000
SUBSETS = {"sft_train_1p5m.jsonl": 1_500_000, "sft_train_100k.jsonl": 100_000}
EXPECTED_SHA256 = {                                   # the files behind README.md
    "sft_train_1p5m.jsonl": "b45c658a5f0cabf959507a33bec3c661d70eda31b08780b302e71de7af8104ff",
    "sft_train_100k.jsonl": "5ba430839785bf1b62862f0f1d85f0c0b1868d10ea0a0d1c0aa7471d5a8c1b5f",
    "sft_val_1k.jsonl": "68fd6d4603ef242c56f69437c924d26e26d3918ba186eda7e61f65a9fe81f6d9",
    "dev_eval.jsonl": "261dc10b7b3d51f70622ce536e549cbb52d2ffc97438cb3d4c497466d99d66b9",
    "test.jsonl": "289d7503096b920ea569fdbaa41980e301627dd70e525d82e2c9dc6afb8df8c7",
}
TASK = ("Predict this material's energy above the convex hull (E_hull) in eV/atom, as computed in the Alexandria PBE "
        "database (0 means on the hull, i.e. thermodynamically stable).")
TEMPLATE = ("{context}\n\nTask: {task}\nReply with one line only, exactly in this form:\nANSWER: <number in eV/atom>\n"
            "Do not add any other text.")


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


def shard_name(k: str) -> str:
    return f"train-{k}-of-00030.parquet"


def get_shards(raw: Path) -> list[Path]:
    raw.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, (size, sha) in SHARDS.items():
        path = raw / shard_name(k)
        if not (path.exists() and path.stat().st_size == size):
            url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{REVISION}/data/{path.name}"
            print(f"downloading {path.name} ({size / 1e6:.0f} MB) ...", flush=True)
            part = path.with_name(path.name + ".part")
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dataset-fetch/1.0"}),
                                        timeout=300) as r, open(part, "wb") as f:
                while c := r.read(1 << 22):
                    f.write(c)
            part.replace(path)
        check(sha256_file(path) == sha, f"{path}: sha256 differs from the pinned revision")
        paths.append(path)
    return paths


# ------------------------------------------------------------------ prompt and answer --------------------------------
def lattice_params(matrix) -> tuple:
    """a, b, c (A) and alpha, beta, gamma (deg) from the 3x3 lattice matrix (rows = vectors)."""
    va, vb, vc = matrix
    norm = lambda v: math.sqrt(sum(x * x for x in v))
    ang = lambda u, v: math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(u, v)) /
                                                             (norm(u) * norm(v))))))
    return norm(va), norm(vb), norm(vc), ang(vb, vc), ang(va, vc), ang(va, vb)


def prompt(formula: str, structure: dict) -> str:
    a, b, c, al, be, ga = lattice_params(structure["lattice"]["matrix"])
    lines = [f"Crystal structure of {formula} (DFT-relaxed, PBE).",
             f"Lattice: a = {a:.4f} A, b = {b:.4f} A, c = {c:.4f} A, alpha = {al:.2f}, beta = {be:.2f}, "
             f"gamma = {ga:.2f} deg",
             f"Sites ({len(structure['sites'])}; element, fractional x y z):"]
    for s in structure["sites"]:
        x, y, z = s["abc"]
        lines.append(f"{s['species'][0]['element']} {x:.4f} {y:.4f} {z:.4f}")
    return TEMPLATE.format(context="\n".join(lines).strip(), task=TASK)


def answer(target: float) -> str:
    v = round(float(target), 3)
    return f"ANSWER: {(0.0 if v == 0 else v):.3f}"


def _reduce(counts: dict[str, int]) -> str:
    g = 0
    for c in counts.values():
        g = math.gcd(g, c)
    return "".join(f"{el}{'' if c // g == 1 else c // g}" for el, c in sorted(counts.items()))


def reduced_formula(sites: list) -> str:
    """Reduced composition from the sites (the split key), e.g. 4 Ce, 1 Bi, 1 Sb, 1 C -> 'BiCCe4Sb'."""
    counts: dict[str, int] = {}
    for s in sites:
        sp = s["species"]
        if len(sp) != 1 or abs(sp[0].get("occu", 1) - 1) > 1e-6:
            raise ValueError("partially occupied site")
        counts[sp[0]["element"]] = counts.get(sp[0]["element"], 0) + 1
    return _reduce(counts)


def formula_key(f: str) -> str:
    """The same key from the dataset's formula string (e.g. 'Li2(TiH3)3'), to check it against the sites."""
    tokens = re.findall(r"[A-Z][a-z]?|\d+|\(|\)", f)
    if not tokens or "".join(tokens) != f:
        raise ValueError(f)
    pos = 0

    def group() -> dict[str, int]:
        nonlocal pos
        counts: dict[str, int] = {}
        while pos < len(tokens) and tokens[pos] != ")":
            if tokens[pos] == "(":
                pos += 1
                sub = group()
                if pos >= len(tokens) or tokens[pos] != ")":
                    raise ValueError(f)
                pos += 1
            elif tokens[pos][0].isalpha():
                sub = {tokens[pos]: 1}
                pos += 1
            else:
                raise ValueError(f)
            mult = 1
            if pos < len(tokens) and tokens[pos].isdigit():
                mult = int(tokens[pos])
                pos += 1
            for el, c in sub.items():
                counts[el] = counts.get(el, 0) + c * mult
        return counts

    counts = group()
    if pos != len(tokens) or not counts or min(counts.values()) < 1:
        raise ValueError(f)
    return _reduce(counts)


# ------------------------------------------------------------------ build ------------------------------------------
def read_shard(path_str: str) -> dict:
    """Entries of one parquet file that pass the filters, and the number dropped for each reason."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path_str)
    dropped = {"over_60_sites": 0, "bad_target": 0, "bad_structure": 0}
    out = {k: [] for k in ("id", "rformula", "target", "prompt")}
    for rg in range(f.metadata.num_row_groups):
        cols = ["material_id", "formula", "e_above_hull", "n_sites", "structure"]
        for r in f.read_row_group(rg, columns=cols).to_pylist():
            v, ns = r["e_above_hull"], r["n_sites"]
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v < -1e-6:
                dropped["bad_target"] += 1
                continue
            if ns is None or ns > MAX_SITES or ns < 1:
                dropped["over_60_sites"] += 1
                continue
            try:
                s = json.loads(r["structure"])
                check(len(s["sites"]) == ns, "site count")
                rf = reduced_formula(s["sites"])
                p = prompt(r["formula"], s)
                check(formula_key(r["formula"]) == rf, "formula")
            except (ValueError, KeyError, TypeError, RuntimeError):
                dropped["bad_structure"] += 1
                continue
            out["id"].append(r["material_id"])
            out["rformula"].append(rf)
            out["target"].append(max(float(v), 0.0))
            out["prompt"].append(p)
    return {"dropped": dropped, **out}


def split_by_formula(groups: dict[str, list[int]]) -> tuple[list, list, list]:
    """Test, dev and train indices; whole formula groups, exactly N_TEST and N_DEV entries."""
    formulas = sorted(f for f in groups if f not in RESERVED)
    random.Random(SEED + ":formula_order").shuffle(formulas)
    test, dev, train = [], [], []
    for f in formulas:
        g = groups[f]
        if len(test) < N_TEST and len(test) + len(g) <= N_TEST:
            test += g
        elif len(test) >= N_TEST and len(dev) < N_DEV and len(dev) + len(g) <= N_DEV:
            dev += g
        else:
            train += g
    check(len(test) == N_TEST and len(dev) == N_DEV, (len(test), len(dev)))
    return test, dev, train


def write_jsonl(path: Path, rows) -> str:
    h = hashlib.sha256()
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            line = json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
            f.write(line)
            h.update(line.encode())
    tmp.replace(path)
    return h.hexdigest()


def build(out: Path, shards: list[Path], workers: int) -> dict:
    with Pool(workers) as pool:
        parts = pool.map(read_shard, [str(p) for p in shards], chunksize=1)
    ids = [x for p in parts for x in p["id"]]
    rf = [x for p in parts for x in p["rformula"]]
    tgt = [x for p in parts for x in p["target"]]
    text = [x for p in parts for x in p["prompt"]]
    dropped = {k: sum(p["dropped"][k] for p in parts) for k in parts[0]["dropped"]}
    del parts
    check(len(set(ids)) == len(ids), "duplicate material ids")
    check(len({hashlib.sha1(t.encode()).digest() for t in text}) == len(text), "duplicate structures")
    groups: dict[str, list[int]] = {}
    for i, f in enumerate(rf):
        groups.setdefault(f, []).append(i)
    test, dev, train = split_by_formula(groups)
    rng = random.Random(SEED + ":order")
    for part in (test, dev, train):
        rng.shuffle(part)

    chat = lambda k: {"messages": [{"role": "user", "content": text[k]},
                                   {"role": "assistant", "content": answer(tgt[k])}]}
    ev = lambda k: {"id": ids[k], "rformula": rf[k], "messages": [{"role": "user", "content": text[k]}],
                    "target": tgt[k], "answer": answer(tgt[k])}
    stats: dict = {"source": f"{HF_REPO}@{REVISION}", "entries_kept": len(ids), "dropped": dropped,
                   "reserved_entries": sum(len(groups.get(f, [])) for f in RESERVED),
                   "formulas": {"test": len({rf[k] for k in test}), "dev": len({rf[k] for k in dev}),
                                "train": len({rf[k] for k in train})},
                   "train_entries": len(train), "train_median_target": statistics.median(tgt[k] for k in train),
                   "counts": {}, "sha256": {}}
    files = [("test.jsonl", map(ev, test), N_TEST), ("dev_eval.jsonl", map(ev, dev), N_DEV),
             ("sft_val_1k.jsonl", map(chat, dev[:N_VAL]), N_VAL)]
    files += [(name, map(chat, train[:n]), n) for name, n in SUBSETS.items()]
    for name, rows, n in files:
        stats["counts"][name] = n
        stats["sha256"][name] = write_jsonl(out / name, rows)
    stats["matches_reported_files"] = {k: stats["sha256"][k] == v for k, v in EXPECTED_SHA256.items()}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="recipes/crystal_stability/data", help="output folder")
    ap.add_argument("--raw", type=Path, help="a folder with the 30 parquet files (checked by sha256)")
    ap.add_argument("--workers", type=int, default=8, help="processes reading the parquet files")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stats = build(out, get_shards(a.raw or out / "raw"), a.workers)
    print(json.dumps(stats, indent=1))
    same = all(stats["matches_reported_files"].values())
    print("all files " + ("match" if same else "DO NOT ALL MATCH") + " the files behind the reported results (sha256)")


if __name__ == "__main__":
    main()
