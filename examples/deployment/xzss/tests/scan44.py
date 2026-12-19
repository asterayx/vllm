from test36 import *


def clip(name, ms):
    a = np.load(name + ".npy")
    return np.pad(a, (80000 - ms * 16, (-len(a) + ms * 16) % 320 + 3200)).tobytes()


def overlap(a, b):
    a, b = ["".join(tokens(x, "cer")) for x in (a, b)]
    return max(
        (k for k in range(1, min(len(a), len(b)) + 1) if a[-k:] == b[:k]), default=0
    )


async def scan(name, lo, hi, step=60):
    out = []
    for ms in range(lo, hi + 1, step):
        w = clip(name, ms)
        a, b = [
            (await call(18407, d, "delta"))["text"] for d in [w[:160000], w[160000:]]
        ]
        row = [ms, a, b, overlap(a, b)]
        out.append(row)
        if row[-1] >= 2 or ms == lo:
            print(name, row, flush=True)
    save("scan" + name, out)


async def main():
    await idle()
    for args in [
        ("plain", 1100, 3100),
        ("lead", 2800, 4850),
        ("twice", 2150, 3450),
        ("emph", 600, 1500),
    ]:
        await scan(*args)


if __name__ == "__main__":
    asyncio.run(main())
