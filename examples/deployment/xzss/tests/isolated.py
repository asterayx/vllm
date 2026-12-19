"""Prepare a fresh XZSS-only lab tree for P31/32 or P33/34.
Run the P30 profile before P31 and P32 to supply the 30-second fixture.
Do not target the service's engine directory.
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent
source = Path.home() / "strata-issue64/repo-perf/vllm"
parser = argparse.ArgumentParser()
parser.add_argument("case", choices=["cache", "verify"])
args = parser.parse_args()
engine = root / ("engine-" + args.case)
engine.mkdir(exist_ok=False)
shutil.copytree(
    source, engine / "vllm", symlinks=True, ignore=shutil.ignore_patterns("__pycache__")
)
rt = engine / "vllm/entrypoints/speech_to_text/realtime"
if args.case == "cache":
    if not (root / "thirty.wav").is_file():
        raise SystemExit("Run p30.py first")
    shutil.copy(root / "split.py", rt)
    shutil.copy(root / "cache_rolling.py", rt / "qwen_rolling.py")
    cmd = ["cache.py", "c31"]
else:
    shutil.copy(root / "verify.py", rt)
    shutil.copy(root / "check_rolling.py", rt / "qwen_rolling.py")
    cmd = ["check.py"]
env = dict(os.environ, XZ_TEST_ROOT=str(root), XZ_ENGINE=str(engine))
subprocess.run([sys.executable, *cmd], cwd=root, env=env, check=True)
