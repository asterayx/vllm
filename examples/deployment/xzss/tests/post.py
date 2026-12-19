from accept36 import *


async def final_check():
    await idle()
    await smoke(8000)
    for mode in ("delta", "preview"):
        await quality36(8000, mode, "livefast")
        await perf(8000, mode, "live20", 1, 640)
    await perf(8000, "rolling", "live", 0, 6400, 30)
    await idle()
    say("accepted")


asyncio.run(final_check())
