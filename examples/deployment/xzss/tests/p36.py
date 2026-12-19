from test36 import *

D = home / "nemochonk-deploy/tune/comm-opt-1"


async def mixed(p, m, name, suite):
    await idle()
    stop = asyncio.Event()
    clips = voices()

    async def live():
        n = 0
        rows = []
        while not stop.is_set():
            q = await batch(p, [d[:192000] for d in clips], m, 8, 1, 3200)
            rows.append({k: v for k, v in q[1].items() if k != "hashes"})
            n += 1
        save(name + "asr", rows)

    async def main():
        try:
            for key in suite:
                if key == "short":
                    (D / name).mkdir()
                    args = [
                        str(D / "p914/.venv/bin/python"),
                        str(D / "p48/steady.py"),
                        name,
                        "3",
                    ]
                else:
                    args = [
                        str(D / "p914/.venv/bin/python"),
                        str(X / "trial.py"),
                        ("warm" if key == "128x16" else "") + name + key,
                        key,
                        "1024" if key == "128x16" else "256",
                    ]
                proc = await asyncio.create_subprocess_exec(*args)
                assert await proc.wait() == 0
        finally:
            stop.set()

    await asyncio.gather(live(), main())


async def final(p, tag):
    await idle()
    await call(p, pcm(A / "samples" / "zh.mp3"), "preview")
    for m in ["delta", "preview", "rolling"]:
        await quality36(p, m, tag)
    for m in ["delta", "preview"]:
        for frame in (640, 6400):
            await perf(p, m, tag + str(frame), 1, frame)
    for m in ["delta", "preview"]:
        await perf(p, m, tag + "solo", 1, 640, 6.4, 1)
    for i in range(3):
        for m in ["delta", "preview"]:
            await perf(p, m, tag + "batch" + str(i), 0, 6400, 11)


async def run():
    if sys.argv[1] == "test":
        await final(int(sys.argv[2]), sys.argv[3])
    else:
        for arg in sys.argv[2:]:
            port, mode, name = arg.split(",")
            await mixed(int(port), mode, name, sys.argv[1].split(","))


if __name__ == "__main__":
    asyncio.run(run())
