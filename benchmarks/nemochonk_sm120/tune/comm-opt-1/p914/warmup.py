# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prime common ML5 decode and sparse-prefill shapes after a profile switch."""

import json
import time
import urllib.request

URL = "http://127.0.0.1:18000"
MODEL = "nemochonk-flash-422b-a24b-preview"


def warmup():
    start = time.monotonic()
    for lengths in (
        (24,),
        (257,),
        (4105,),
        (65784,),
        (43, 59, 85, 137, 161, 191, 225, 241),
    ):
        with urllib.request.urlopen(URL + "/metrics", timeout=5) as response:
            text = response.read().decode()
        busy = [
            line.split()[1]
            for line in text.splitlines()
            if line.startswith(
                ("vllm:num_requests_running{", "vllm:num_requests_waiting{")
            )
        ]
        if len(busy) != 2 or any(map(float, busy)):
            print("Warmup skipped because the engine is busy", flush=True)
            return
        payload = {
            "model": MODEL,
            "prompt": [[1000 + i] * length for i, length in enumerate(lengths)],
            "max_tokens": 12,
            "min_tokens": 12,
            "ignore_eos": True,
            "temperature": 0,
        }
        req = urllib.request.Request(
            URL + "/v1/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            data = json.load(response)
        if data["usage"]["completion_tokens"] != 12 * len(lengths):
            raise RuntimeError("Incomplete warmup request")
        print(lengths, round(time.monotonic() - start, 3), flush=True)


if __name__ == "__main__":
    warmup()
