"""Aggregate numeric measurements only. Keep audio, prompts, texts and hashes out."""

import ast, json, statistics as st
from pathlib import Path

root = Path(__file__).resolve().parent


def read(k):
    return json.loads((root / (k + ".json")).read_text())


def compact(k):
    if isinstance(read(k), list):
        return read(k)
    return {x: v for x, v in read(k).items() if x not in ("hashes", "times", "details")}


def agg(g):
    rows = [read(k.stem) for k in sorted(root.glob("p43" + g + "[0-9].json"))]
    if not rows:
        return {}

    def med(values):
        return round(st.median(values), 3)

    a = {
        "rounds": len(rows),
        "ttft_s": med(x["8x8"]["tt"] for x in rows),
        "decode": med(x["8x8"]["dec"] for x in rows),
        "out": med(x["8x8"]["out"] for x in rows),
        "preempt": sum(x["8x8"]["dt"]["num_preemptions_total"] for x in rows),
        "sessions": sum(x["asr"]["n"] for x in rows),
        "tail95": med(x["asr"]["tail"][1] for x in rows),
        "first50": med(x["asr"]["first"][0] for x in rows),
    }
    if "short" in rows[0]:
        a["single"] = med(t for x in rows for t in x["short"])
    if rows[0]["asr"]["gap"]:
        a["gap95"] = med(x["asr"]["gap"][1] for x in rows)
    return a


def micros(file):
    return [
        ast.literal_eval(line.split(" ", 1)[1])
        for line in (root / file).read_text().splitlines()
        if "'kind':" in line and line.split(" ", 1)[1].startswith("{")
    ]


def run():
    groups = {k: agg(k) for k in "ABDCEFGHIJKL"}
    print(json.dumps(groups, indent=1))
    out = {"micro": micros("micro.log") + micros("sense.log"), "mixed": groups}
    keys = "host qwen43 screen fault43 oldpreview golddelta iso1 iso4 iso8 iso8long isopreview rev1 rev4 rev8 revlong revpreview revfastpreview revfastdelta best1 best4 best8 bestlong bestpreview bestfastpreview bestfastdelta dense live43long live438 live43preview live43delta opus8000 opus18407 matched43 serialoldpreview serialnewpreview paired20 repeat43 node0long node0pair sameKpreview sameLpreview paceKpreview paceLpreview"
    keys += " " + " ".join(
        "revbulk" + str(i) + k for i in range(3) for k in ("delta", "preview")
    )
    keys += " " + " ".join(
        "fast43_" + str(i) + k for i in range(4) for k in ("delta", "preview")
    )
    for k in keys.split():
        if (root / (k + ".json")).exists():
            out[k] = compact(k)
    for prefix in ("same", "pace"):
        snapshots = [root / (prefix + i + "preview.json") for i in "KL"]
        if all(p.is_file() for p in snapshots):
            left, right = [json.loads(p.read_text())["hashes"] for p in snapshots]
            assert len(left) == len(right) == 48
            out[prefix + "_identical_finals"] = sum(x == y for x, y in zip(left, right))
    for k in sorted(root.glob("p43[A-L][0-9].json")):
        out[k.stem] = read(k.stem)
    for k in ("iso", "rev", "best", "same", "live"):
        path = root / (k + ".metrics")
        if path.exists():
            out[k + "_metrics"] = {
                line.split()[0]: float(line.split()[1])
                for line in path.read_text().splitlines()
            }
    (root / "results43.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    run()
