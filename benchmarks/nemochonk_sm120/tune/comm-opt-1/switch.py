# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Apply a tested profile after draining. Keep benchmark records intact."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILES = {
    "long": "z21kv",
    "p17": "p17m",
    "p14": "r914extended",
    "rapid": "rapid",
    "p3": "long",
    "fast": "fast",
}


def switch(key, root=ROOT):
    label = key
    if key != "original":
        cfg = json.loads((root / (PROFILES[key] + ".json")).read_text())
        if key in ("long", "p17") and not (root.parent / "long_mix.py").is_file():
            raise SystemExit("Missing long_mix.py. Use p14 for the previous profile.")
        if key in ("long", "p17", "p14", "rapid"):
            lib = Path(cfg["env"]["NEMO_DECODE_GEMV"])
            module = root.parents[1] / (
                "vllm/vllm/models/mistral/mistral_large5/nvidia/small_projection.py"
            )
            if not lib.is_file() or not module.is_file():
                raise SystemExit(
                    "Missing decode kernel or module. Use p3 to roll back."
                )
        if key == "fast" and not Path(cfg["env"]["NCCL_TUNER_PLUGIN"]).is_file():
            raise SystemExit("Missing NCCL tuner plugin")
        label = f"switch-{key}-{time.time_ns()}"
        (root / (label + ".json")).write_text(json.dumps(cfg, indent=2) + "\n")
    subprocess.run([sys.executable, "apply.py", label, "none"], cwd=root, check=True)
    if key in ("long", "p17", "p14"):
        result = subprocess.run(
            [sys.executable, "p914/warmup.py"], cwd=root, check=False
        )
        if result.returncode:
            print(
                "Warmup failed. Check the engine before sending traffic.",
                file=sys.stderr,
            )
            return result.returncode
    print("Profile", key, "is ready.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=[*PROFILES, "original"])
    raise SystemExit(switch(parser.parse_args().profile))
