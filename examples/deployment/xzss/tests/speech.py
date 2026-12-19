from lab import *
from rapidfuzz.distance import Levenshtein
import unicodedata

sys.path.insert(0, str(Q / "eval-libs"))
from opencc import OpenCC

converter = OpenCC("t2s")


def tokens(t, metric):
    s = converter.convert(unicodedata.normalize("NFKC", t)).lower()
    if metric == "cer":
        return [c for c in s if c.isalnum()]
    return re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", s)


async def evaluate(k, p, tag, ms=None, width=4):
    items = [
        r["sample"]
        for r in json.loads((Q / "production-evaluation.json").read_text())["results"]
    ]
    assert len(items) == 48
    async with client() as c:

        async def case(a):
            path = Q / "samples" / a["file"]
            row = await (rt(p, path, ms) if k == "t" else file(c, p, path))
            m = a["metric"]
            x = tokens(a["reference"], m)
            y = tokens(row[2], m)
            return {
                "group": a["group"],
                "metric": m,
                "ref": len(x),
                "err": Levenshtein.distance(x, y),
                "len": len(y),
                "time": round(row[0], 4),
                "audio": round(row[1], 3),
            }

        rows = []
        s = now()
        for i in range(0, len(items), width):
            rows.extend(await asyncio.gather(*(case(a) for a in items[i : i + width])))
    out = {
        "speed": round(sum(v["audio"] for v in rows) / (now() - s), 3),
        "width": width,
    }
    for m in ("cer", "mer"):
        g = [v for v in rows if v["metric"] == m]
        assert len(g) == 24
        n = sum(r["ref"] for r in g)
        e = sum(r["err"] for r in g)
        out[m] = [e, n, round(100 * e / n, 3)]
    say(tag, k, out)
    save(tag + k + "quality", dict(summary=out, rows=rows))
    return out


if __name__ == "__main__":
    asyncio.run(
        evaluate(
            sys.argv[1],
            int(sys.argv[2]),
            sys.argv[3],
            int(sys.argv[4]) if len(sys.argv) > 4 else None,
        )
    )
