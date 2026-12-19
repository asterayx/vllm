"""Conservative cross-boundary check, limited to consecutive Han characters."""

import json
import math
import re

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
EDGE = " \t\n\r。，、！？；：…,.!?;:"
SIDE = 39200  # 2.45s per side, under the existing 5s worker limit.
TIMED = 1 << 31


def candidate(left, right):
    """Return (leading context, suspected duplicate, trailing context) or None."""
    left = left.rstrip(EDGE)
    for k in range(min(8, len(left) - 2, len(right) - 2), 1, -1):
        word = left[-k:]
        if not right.startswith(word):
            continue
        before = left[-k - 2 : -k]
        after = right[k : k + 2]
        if HAN.fullmatch(before + word + after):
            return before, word, after
    return None


def trim_count(match, evidence):
    """A single occurrence spanning the seam with contiguous context on both sides."""
    if match is None or not evidence:
        return 0
    before, word, after = match
    try:
        pairs = json.loads(evidence)
        if not isinstance(pairs, list) or len(pairs) > 256:
            return 0
        letters = []
        times = []
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2:
                return 0
            char, t = pair
            if (
                not isinstance(char, str)
                or type(t) not in (float, int)
                or not math.isfinite(t)
                or not 0 <= t < 5
            ):
                return 0
            if char in EDGE:
                continue
            if len(char) != 1 or not HAN.fullmatch(char):
                return 0
            if times and t <= times[-1]:
                return 0
            letters.append(char)
            times.append(t)
    except (ValueError, TypeError, OverflowError, RecursionError):
        return 0
    joined = "".join(letters)
    if joined.find(word) != joined.rfind(word):
        return 0
    anchor = joined.find(before + word + after)
    if anchor < 0:
        return 0
    start = anchor + len(before)
    end = start + len(word) - 1
    seam = SIDE / 16000
    # Reject a match that belongs entirely to either side or spans a long pause.
    if times[start] > seam + 0.15 or times[end] < seam - 0.12:
        return 0
    if times[start - 1] >= seam or times[end + 1] <= seam:
        return 0
    if any(times[i + 1] - times[i] > 0.54 for i in range(start - 1, end + 1)):
        return 0
    return len(word)
