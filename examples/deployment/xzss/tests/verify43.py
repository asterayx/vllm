"""Verify the observed ASR worker, socket and telemetry without reading credentials."""

import json, os, subprocess as sp, time, urllib.parse
from deploy43 import root, unit, ctl, pid, get


def run():
    worker = pid("xz-asr-draft")
    api = pid(unit)
    assert worker and api
    assert (root / "xz-asr-draft.service").read_bytes() == (
        root.home() / ".config/systemd/user/xz-asr-draft.service"
    ).read_bytes()
    assert f"PYTHONPATH={root}/engine".encode() in (
        root / f"/proc/{api}/environ"
    ).read_bytes().split(b"\0")
    assert os.sched_getaffinity(worker) == set(range(36, 44))
    assert ctl("is-enabled", "xz-asr-draft") == "enabled"
    assert json.loads(get(3000, "api/health"))["database"] == "ok"
    dashboard = json.loads((root / "telemetry/dashboard.json").read_text())
    panel = next(p for p in dashboard["panels"] if p["id"] == 14)
    target = next(t for t in panel["targets"] if t["legendFormat"] == "文字变化间隔")
    path = "api/v1/query?" + urllib.parse.urlencode({"query": target["expr"]})
    for _ in range(8):
        series = json.loads(get(19090, path))["data"]["result"]
        if series and series[0]["value"][1] != "NaN":
            break
        time.sleep(5)
    assert len(series) == 1 and float(series[0]["value"][1]) > 0, series
    mounted = sp.check_output(
        [
            "docker",
            "exec",
            "telemetry-grafana-1",
            "cat",
            "/var/lib/grafana/dashboards/vllm-qwen38-rtxpro5000.json",
        ]
    )
    assert json.loads(mounted) == dashboard
    print(
        "mounted",
        dashboard["version"],
        "series",
        series[0]["value"][1],
        "health",
        get(8000, "health"),
    )


if __name__ == "__main__":
    run()
