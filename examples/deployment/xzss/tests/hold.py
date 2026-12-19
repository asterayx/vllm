from phase28 import *


async def hold(tag):
    async with instance(tag, "t", **tkw(8)) as p:
        for i in range(1100):
            if Path(tag + ".stop").exists():
                break
            await asyncio.sleep(1)


asyncio.run(hold(sys.argv[1]))
