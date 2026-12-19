import os, time, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import json


def sample(node):
    os.sched_setaffinity(0, range(node, node + 8))

    def make(i):
        os.sched_setaffinity(0, [node + i])
        return np.ones(2**23, "f"), np.ones(2**23, "f")

    with ThreadPoolExecutor(8) as pool:
        data = list(pool.map(make, range(8)))

        def copy(pair):
            for _ in range(6):
                np.copyto(*pair)

        t = time.perf_counter()
        list(pool.map(copy, data))
        return round(8 * 6 * 2**25 / (time.perf_counter() - t) / 1e9, 2)


def metrics():
    pid = subprocess.check_output(
        ["systemctl", "--user", "show", "-p", "MainPID", "--value", "xz-asr-draft"],
        text=True,
    ).strip()
    d = Path("/proc") / pid

    def cpu():
        return sum(map(int, (d / "stat").read_text().split()[13:15])) / os.sysconf(
            "SC_CLK_TCK"
        )

    start = time.monotonic()
    old = cpu()
    time.sleep(12)
    return {
        "cores": round((cpu() - old) / (time.monotonic() - start), 3),
        "status": [
            x
            for x in (d / "status").read_text().splitlines()
            if x.split(":")[0] in ("VmRSS", "Threads", "Cpus_allowed_list")
        ],
    }


if __name__ == "__main__":
    print(
        json.dumps(dict(worker=metrics(), copy_GBps=[sample(4), sample(36)])),
        flush=True,
    )
