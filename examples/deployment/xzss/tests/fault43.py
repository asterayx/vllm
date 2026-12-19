"""Private test instance only. Temporarily stop the new pre-production worker."""

from test43 import *


def service(*args):
    sp.run(["systemctl", "--user", *args, "xz-asr-draft"], check=True)


async def fault():
    p = 18407
    await idle()
    pid = (
        sp.check_output(
            [
                "systemctl",
                "--user",
                "show",
                "--value",
                "-p",
                "MainPID",
                "aux-qwen3-asr-realtime",
            ]
        )
        .strip()
        .decode()
    )
    assert b"XZ_ASR_DRAFT_SOCKET=" not in Path("/proc", pid, "environ").read_bytes()
    data = pcm(A / "samples" / "zh.mp3")[:192000]
    baseline = await call(p, data, "delta")
    try:
        service("stop")
        lost = await call(p, data, "preview", 1, 640)
        assert lost["first"] >= 5000 and lost["text"] == baseline["text"]
    finally:
        service("start")
    await asyncio.sleep(2)
    recovered = await call(p, data, "preview", 1, 640)
    assert recovered["first"] < 1000 and recovered["text"] == baseline["text"]
    save("fault43", dict(first_ms=[lost["first"], recovered["first"]], same=True))
    say("fallback and recovery", read("fault43"))


if __name__ == "__main__":
    asyncio.run(fault())
