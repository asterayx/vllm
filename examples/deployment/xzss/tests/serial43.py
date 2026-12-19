from test43 import *


async def serial():
    await idle()
    for p, k in [(8007, "serialold"), (18407, "serialnew")]:
        await quality36(p, "preview", k, 1)
    a = read("serialoldpreview")
    b = read("serialnewpreview")
    print("final equality", sum(x == y for x, y in zip(a["hashes"], b["hashes"])))


if __name__ == "__main__":
    asyncio.run(serial())
