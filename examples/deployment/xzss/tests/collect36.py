"""Purely local report. Do not include any audio, transcript, prompt or user data."""

import json, statistics as st, re
from pathlib import Path

root = Path.home() / "aux-opt-p3036"


def read(key):
    return json.loads((root / (key + ".json")).read_text())


def compact(d):
    return {k: v for k, v in d.items() if k not in ("details", "hashes", "rows")}


out = {}
out["profile"] = dict(cpu=read("p30"), gpu=compact(read("auxp30t.stats")))
out["profile"]["gpu"].pop("top", None)
out["partition"] = {}
for tag in ["ref", "p31", "p32"]:
    out["partition"][tag] = {
        width: {"times": [row[0] for row in results["rows"]], **compact(results)}
        for width, results in read(tag).items()
    }
out["verify"] = {}
for stage in (33, 34):
    rows = [
        list(map(float, s.split()[2:]))
        for s in (root / "verifyt.log").read_text().splitlines()
        if s.startswith("VERIFY " + str(stage) + " ")
    ]
    out["verify"][stage] = dict(
        count=len(rows),
        matched=sum(r[3] for r in rows),
        original_ms=st.mean(r[4] for r in rows),
        verify_ms=st.mean(r[5] for r in rows),
        hits=sum(r[1] for r in rows),
        draft=sum(r[0] for r in rows),
        realign=sum(r[2] for r in rows),
    )
out["speech"] = {}
for tag in [
    "live",
    "base",
    "iso",
    "paced",
    "livepace",
    "gatesolo",
    "gate",
    "gate640",
    "gate6400",
    "gatebatch0",
    "gatebatch1",
    "gatebatch2",
    "final",
    "base0",
    "base1",
    "base2",
    "live0",
    "live1",
    "live2",
    "iso0",
    "iso1",
    "iso2",
]:
    for mode in ("delta", "rolling", "preview"):
        key = tag + mode
        if (root / (key + ".json")).exists():
            out["speech"][key] = compact(read(key))
out["main"] = {}
for pattern in ["aux36?8x8", "r?368x8", "warmp36w?128x16"]:
    for f in sorted(root.glob(pattern + ".json")):
        s = read(f.stem)["summary"]
        out["main"][f.stem] = {
            k: s[k] for k in ("tt", "worst", "dec", "out", "peak", "queue", "dt")
        }
for f in ["mix.log", "mix2.log"]:
    for name, val in re.findall("^steady (\\w+) (\\S+)", (root / f).read_text(), re.M):
        out["main"][name] = float(val)
for name in ("delta", "preview"):
    keys = ["ra36", "rd36", "rf36"] if name == "delta" else ["rb36", "rc36", "re36"]
    rows = [out["main"][k + "8x8"] for k in keys if k + "8x8" in out["main"]]
    if len(rows) == 3:
        out["main"]["interleaved_" + name] = {
            k: round(st.median(r[k] for r in rows), 4)
            for k in ("tt", "worst", "dec", "out")
        }
print("ASR", len(out["speech"]), "Main", len(out["main"]))
(root / "results36.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False) + "\n"
)
