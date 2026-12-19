from phase28 import *


async def run():
    async with instance("verify", "t", **tkw(8)) as p:
        for n, a in enumerate(
            json.loads((Q / "production-evaluation.json").read_text())["results"]
        ):
            data = pcm(Q / "samples" / a["sample"]["file"])
            if len(data) < 75000:
                continue
            fn = X / "tmpcheck.wav"
            fn.write_bytes(wavebytes(data[: min(160000, len(data))]))
            try:
                await roll(p, fn, 4000 if len(data) > 130000 else 2000)
            except Exception:
                if n < 5:
                    raise
                traceback.print_exc()
        fn.unlink()


asyncio.run(run())
