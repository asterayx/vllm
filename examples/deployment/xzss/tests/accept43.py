from test43 import *
from accept36 import smoke


async def run(p, tag):
    await idle()
    await streamcheck(p, tag + "long", 8, 30)
    await streamcheck(p, tag + "8")
    await streamcheck(p, tag + "4", 4)
    await streamcheck(p, tag + "1", 1)
    await smoke(p)
    await quality36(p, "preview", tag, 8, 1)
    for m in ("preview", "delta"):
        await quality36(p, m, tag + "fast", 4)
    for i in range(3):
        for m in ("preview", "delta") if i == 1 else ("delta", "preview"):
            await perf(p, m, tag + "bulk" + str(i), 0, 6400, 11)


if __name__ == "__main__":
    asyncio.run(run(int(sys.argv[1]), sys.argv[2]))
