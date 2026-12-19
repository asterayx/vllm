from test43 import *

D = home / "nemochonk-deploy/tune/comm-opt-1"


async def check(p, mode, name, suite):
    await idle()
    stop = asyncio.Event()
    clips = voices()
    data = {}

    async def live():
        first = []
        tails = []
        gaps = []
        revs = []
        late = []
        while not stop.is_set():
            rows, out = await batch(p, [d[:192000] for d in clips], mode, 8, 1, 640)
            for r in rows:
                if r["first"]:
                    first.append(r["first"])
                tails.append(r["tail"])
                revs.append(r["rev"])
                visible = [t for t, f, b in r["timeline"] if b]
                gaps.extend(b - a for a, b in zip(visible, visible[1:]))
                stable = [t for t, f, b in r["timeline"] if f]
                if stable:
                    late.append(stable[0] - 5000)
        data["asr"] = dict(
            n=len(revs),
            first=stats(first),
            tail=stats(tails),
            revs=stats(revs),
            gap=stats(gaps) if gaps else [],
            late=stats(late) if late else [],
        )

    async def aux(c, k):
        times = []
        i = 0
        start = now()
        limit = dict(r=11, e=10, f=5)[k] if os.environ.get("FIXED_AUX") else None
        while not stop.is_set() and (limit is None or i < limit):
            t = now()
            if k in "re":
                await req(c, k, 8000, pairs[i % 12][0], docs(i + 100, 16, 10))
            else:
                await file(c, 8000, A / "samples/en.flac")
            times.append(1000 * (now() - t))
            i += 1
            try:
                await asyncio.wait_for(
                    stop.wait(),
                    max(0.01, start + i * dict(r=1.1, e=1.2, f=2.4)[k] - now()),
                )
            except TimeoutError:
                pass
        data[k] = dict(n=i, ms=stats(times))

    async def main():
        try:
            for key in suite.split(","):
                if key == "short":
                    (D / name).mkdir()
                    args = [
                        str(D / "p914/.venv/bin/python"),
                        str(D / "p48/steady.py"),
                        name,
                        "2",
                    ]
                else:
                    tag = ("warm" if key == "128x16" else "") + name + key
                    args = [
                        str(D / "p914/.venv/bin/python"),
                        str(X / "trial.py"),
                        tag,
                        key,
                        "1024" if key == "128x16" else "256",
                    ]
                proc = await asyncio.create_subprocess_exec(*args)
                assert await proc.wait() == 0
                if key == "short":
                    data[key] = [
                        r["decode_tps"]
                        for r in json.loads((D / name / "steady.json").read_text())
                    ]
                else:
                    data[key] = read(tag)["summary"]
        finally:
            stop.set()

    async with client() as c:
        await asyncio.gather(
            live(), main(), *(aux(c, k) for k in os.environ.get("AUX_LOAD", "ref"))
        )
    save(name, data)
    say(name, data["asr"])


async def main():
    for arg in sys.argv[2:]:
        port, mode, name = arg.split(",")
        await check(int(port), mode, name, sys.argv[1])


if __name__ == "__main__":
    asyncio.run(main())
