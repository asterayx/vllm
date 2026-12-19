"""Atomic user service override, guarded restart and automatic rollback."""

import fcntl
import json
import re
import subprocess as sp
import sys
import time
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent
unit = "aux-qwen3-asr-realtime.service"
conf = Path.home() / ".config/systemd/user" / (unit + ".d") / "97-asr-p43.conf"
content = f"[Service]\nEnvironment=PYTHONPATH={root}/engine\nEnvironment=XZ_ASR_DRAFT_SOCKET=%t/xz-asr-draft/preview.sock\n"


def ctl(*args):
    return sp.check_output(
        ["systemctl", "--user", *args], text=True, timeout=180
    ).strip()


def pid(name):
    return int(ctl("show", "--value", "-p", "MainPID", name))


def get(port, path):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/{path}", timeout=4) as resp:
        return resp.read().decode()


def snapshot():
    for p in (18000, 8007):
        txt = get(p, "metrics")
        for key in ("num_requests_running", "num_requests_waiting"):
            xs = re.findall(r"^vllm:" + key + r"\{[^}]*\} (\S+)", txt, re.MULTILINE)
            if not xs or any(map(float, xs)):
                return None
    if float(re.search(r"^vllm:websocket_connections_active (\S+)", txt, re.MULTILINE)[1]):
        return None
    return tuple(
        re.findall(
            r"^vllm:(?:websocket_connections_total|request_queue_time_seconds_count)(?:\{[^}]*\})? (\S+)",
            txt,
            re.MULTILINE,
        )
    )


def quiet():
    prev = None
    since = time.monotonic()
    for _ in range(150):
        cur = snapshot()
        if cur and cur == prev and time.monotonic() - since >= 10:
            return
        if not cur or cur != prev:
            since = time.monotonic()
        prev = cur
        time.sleep(1)
    raise RuntimeError("No idle window")


def config(enable):
    if enable:
        with conf.open("x") as stream:
            stream.write(content)
    else:
        assert conf.read_text() == content
        conf.unlink()
    ctl("daemon-reload")


def restart():
    ctl("--job-mode=ignore-requirements", "restart", unit)
    for _ in range(90):
        try:
            if (
                json.loads(get(8000, "health"))["status"] == "ok"
                and pid(unit)
                and ctl("is-active", unit) == "active"
            ):
                return
        except (OSError, ValueError, sp.SubprocessError):
            time.sleep(1)
            continue
        time.sleep(1)
    raise RuntimeError("ASR did not become ready")


def run(enable):
    if enable:
        import os

        sock = Path(f"/run/user/{os.getuid()}/xz-asr-draft/preview.sock")
        assert sock.is_socket() and ctl("is-active", "xz-asr-draft") == "active"
        for f in (root / "candidate").glob("*.py"):
            assert (
                root / "engine/vllm/entrypoints/speech_to_text/realtime" / f.name
            ).read_bytes() == f.read_bytes()
    assert json.loads(get(8000, "health"))["status"] == "ok"
    fixed = [
        "nemochonk-flash-18000",
        "aux-model-gateway",
        "aux-qwen3-reranker",
        "aux-qwen3-embedding",
        "aux-whisper-asr",
    ]
    before = list(map(pid, fixed))
    old = pid(unit)
    assert all(before) and old
    quiet()
    changed = False
    config(enable)
    try:
        quiet()
        assert pid(unit) == old and before == list(map(pid, fixed))
        print(time.ctime(), "idle, switching ASR", old, flush=True)
        changed = True
        restart()
        assert before == list(map(pid, fixed)) and old != pid(unit)
        env = Path("/proc", str(pid(unit)), "environ").read_bytes().split(b"\0")
        assert (f"PYTHONPATH={root}/engine".encode() in env) == enable
        if enable:
            assert f"XZ_ASR_DRAFT_SOCKET={sock}".encode() in env
            assert sock.is_socket() and ctl("is-active", "xz-asr-draft") == "active"
        print(time.ctime(), "healthy", pid(unit), "unchanged", before)
    except BaseException:
        config(not enable)
        if changed:
            if ctl("show", "--value", "-p", "ActiveState", unit) == "active":
                quiet()
            restart()
        raise


if __name__ == "__main__":
    with (root / "deploy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert sys.argv[1] in ("apply", "restore")
        run(sys.argv[1] == "apply")
