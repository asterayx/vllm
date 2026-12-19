from wire44 import *


async def go():
    await idle()
    out = []
    for name, ms in [("plain", 1700), ("twice", 2690), ("plain", 2120)]:
        w = clip(name, ms)
        for mode in ["preview", "delta"]:
            r = await replay(w, "opus", mode == "preview", mode, 5)
            say(name, ms, mode, r["text"], r["trace"][-5:])
            out.append(dict(name=name, ms=ms, mode=mode, **r))
    save(sys.argv[1] + "-paced", out)


asyncio.run(go())
