"""Verify the production gateway and expose only timings and aggregate error rates."""

from test43 import *
from accept36 import smoke
from opus43 import run as opus


async def verify():
    await idle()
    await smoke(8000)
    await streamcheck(8000, "live438", 8)
    await opus(8000)
    await streamcheck(8000, "live43long", 8, 30)
    for m in ("delta", "preview"):
        await quality36(8000, m, "live43", 4)
    await idle()
    assert read("live438")["drafts"][0] >= 8
    assert read("live438")["first"][0] < 700
    assert read("live43long")["sessions"] == 8
    async with client() as c:
        response = await c.get(url(8000) + "/health")
        assert all(v == "ok" for v in response.json()["services"].values())
        txt = (await c.get(url(8007) + "/metrics")).text
        assert (
            float(re.search(r"^vllm:websocket_connections_active (\S+)", txt, re.M)[1])
            == 0
        )
        assert (
            float(re.search(r"^xz_asr_preview_gap_seconds_count (\S+)", txt, re.M)[1])
            > 0
        )
        assert (
            float(re.search(r"^xz_asr_cpu_draft_missed_total (\S+)", txt, re.M)[1]) == 0
        )
    say("checks OK")


if __name__ == "__main__":
    asyncio.run(verify())
