from pathlib import Path
import sqlite3, subprocess as sp, json, collections

for path in Path(".").glob("auxp30?.nsys-rep"):
    f = path.with_suffix(".sqlite")
    if not f.exists():
        sp.run(
            ["nsys", "export", "--type=sqlite", "-o", str(f), str(path)],
            stdout=sp.DEVNULL,
            stderr=sp.DEVNULL,
            check=True,
        )
    db = sqlite3.connect("file:" + str(f) + "?mode=ro", uri=True)
    rows = db.execute(
        "select s.value,sum(k.end-k.start)/1e6,count(*) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id group by s.value order by 2 desc"
    ).fetchall()
    out = collections.Counter()
    for s, t, n in rows:
        l = s.lower()
        key = next(
            (
                k
                for k, patterns in [
                    (
                        "comm",
                        [
                            "nccl",
                            "allreduce",
                            "all_reduce",
                            "cross_device",
                            "reduce_scatter",
                        ],
                    ),
                    ("attention", ["attention", "attn", "flash", "fmha", "paged"]),
                    ("gemv", ["gemv"]),
                    ("gemm", ["gemm", "cutlass", "matmul", "xmma", "mma_"]),
                    ("norm", ["norm"]),
                    ("element", ["elementwise", "vectorized"]),
                ]
                if any(p in l for p in patterns)
            ),
            "other",
        )
        out[key] += t
    stats = {
        "kernels": sum(n for s, t, n in rows),
        "duration_ms": round(sum(out.values()), 2),
        "pct": {k: round(100 * v / sum(out.values()), 2) for k, v in out.items()},
        "top": [(s[:104], round(t, 3), n) for s, t, n in rows[:15]],
    }
    print(path, stats["kernels"], stats["pct"], [k[0][:44] for k in stats["top"][:4]])
    f.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
