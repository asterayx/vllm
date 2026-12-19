import json, collections


def read(name):
    with open(name + ".json") as f:
        return json.load(f)


def compare(tag):
    rows = read("p44base-wire")
    new = read(tag + "-wire")
    assert len(rows) == len(new) == 82
    counts = collections.Counter()
    for x, y in zip(rows, new):
        for field in ("name", "ms", "codec", "verified_samples"):
            assert x[field] == y[field]
        name = x["name"]
        repeated = name in ("twice", "emph")
        counts["repeated" if repeated else "once"] += 1
        if x["k"] >= 2:
            counts["beforeRepeat" if repeated else "beforeOnce"] += 1
        if y["k"] >= 2:
            counts["afterRepeat" if repeated else "afterOnce"] += 1
        if x["text"] != y["text"]:
            counts["changedRepeat" if repeated else "changedOnce"] += 1
            if (
                not repeated
                and x["segments"][0] == y["segments"][0]
                and x["segments"][1][x["k"] :] == y["segments"][1]
            ):
                counts["exactTrim"] += 1
            else:
                print("other", x["name"], x["codec"], x["ms"], x["text"], y["text"])
        elif not repeated and x["k"] >= 2:
            print("abstained", name, x["codec"], x["ms"], x["k"])
    print(counts)
    return counts


if __name__ == "__main__":
    import sys

    compare(sys.argv[1])
