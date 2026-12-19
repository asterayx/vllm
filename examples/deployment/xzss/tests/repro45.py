"""Replay an external WAV against the instrumented loopback instance only.

python repro45.py TAG /path/to/source.wav [--lanes 1|8]
Use the same working directory as hold.py. No audio or transcript is written.
"""

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import re
import wave

from wire44 import idle, replay, stats


def read_window(source, cut_ms):
    with wave.open(str(source), "rb") as f:
        assert f.getparams()[:3] == (1, 2, 16000)
        f.setpos(16 * (cut_ms - 5000))
        data = f.readframes(160000)
        assert len(data) == 320000
        return data


async def test(args, codec, cut):
    await idle()
    log = Path(args.tag + "t.log")
    offset = log.stat().st_size
    data = read_window(args.source, cut)
    expected = []
    rows = await asyncio.gather(
        *(
            replay(data, codec, pace=True, width=5, batch_digests=expected)
            for _ in range(args.lanes)
        )
    )
    with log.open("rb") as fp:
        fp.seek(offset)
        actual = re.findall(
            r"LAB44_SEGMENT (\d+) ([0-9a-f]{64})", fp.read().decode(errors="replace")
        )
    assert len(expected) == 2 * args.lanes and Counter(actual) == Counter(expected)
    gray = done = 0
    gaps = []
    for row in rows:
        left, right = row["segments"]
        assert len(left) == 36 and left.rstrip("。").endswith(args.phrase)
        drafts = [
            (t, s[len(left) :])
            for t, _, n, s in row["trace"]
            if n == len(left)
        ]
        assert drafts and drafts[0][1] == ""
        gaps.append(next(t for t, s in drafts if s) - drafts[0][0])
        gray += any(args.phrase in s for _, s in drafts)
        done += args.phrase in right
        if args.check:
            assert len(row["text"]) == 54 and row["text"].count(args.phrase) == 1
    result = dict(
        codec=codec,
        cut_ms=cut,
        sessions=len(rows),
        repeated_gray=gray,
        repeated_final=done,
        next_gray_s=stats(gaps),
        first_s=stats([r["trace"][0][0] for r in rows]),
        tail_s=stats([r["trace"][-1][0] - 10 for r in rows]),
    )
    print(json.dumps(result), flush=True)
    if args.check:
        assert gray == done == 0


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("source", type=Path)
    parser.add_argument("--lanes", type=int, choices=(1, 8), default=1)
    parser.add_argument("--phrase", default="政府的态度")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for codec, cut in [("opus", 6240), ("pcm16", 6220)]:
        await test(args, codec, cut)


if __name__ == "__main__":
    asyncio.run(main())
