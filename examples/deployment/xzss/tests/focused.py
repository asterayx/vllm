from test36 import *


async def check():
    items = samples()[24:32]
    assert all(a["metric"] == "cer" for a, d in items)
    out = []
    for trial in range(3):
        for m in ["preview", "delta"] if trial != 1 else ["delta", "preview"]:
            await idle()
            rows, summary = await batch(8000, [d for a, d in items], m, 8, 1)
            pairs = [
                (tokens(a["reference"], "cer"), tokens(r["text"], "cer"))
                for (a, d), r in zip(items, rows)
            ]
            errors = [Levenshtein.distance(x, y) for x, y in pairs]
            result = dict(
                mode=m,
                errors=errors,
                total=sum(errors),
                ref=sum(len(x) for x, y in pairs),
                first=summary["first"],
                tail=summary["tail"],
            )
            out.append(result)
            save("focused", out)
            say(result)


asyncio.run(check())
