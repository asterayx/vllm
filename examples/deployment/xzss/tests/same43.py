"""A/B the two preview paths on *one* isolated process. Toggle its private socket symlink only while idle."""

from mix43 import check
from test43 import *


async def select(active):
    await idle()
    path = X / "lab43.sock"
    backend = Path(f"/run/user/{os.getuid()}/xz-asr-draft/preview.sock")
    assert backend.is_socket()
    assert not path.exists() or path.is_symlink()
    if path.is_symlink():
        path.unlink()
    if active:
        path.symlink_to(backend)
    assert path.is_socket() == active


async def run():
    port = 18407
    for k in ["K1", "L1", "L2", "K2", "L3", "K3"]:
        await select(k.startswith("L"))
        await check(port, "preview", "p43" + k, "8x8")
    for k in ["K", "L"]:
        await select(k == "L")
        await quality36(port, "preview", "same" + k, 1)
        await quality36(port, "preview", "pace" + k, 8, 1)
    await select(True)


if __name__ == "__main__":
    asyncio.run(run())
