import json, urllib.request, urllib.parse, time
from pathlib import Path

output = Path(__file__).with_name("dashboard.json")
base = json.loads(output.read_text())
ds = dict(type="prometheus", uid="prometheus")
d = dict(
    title="XZSS  /  四模型推理集群",
    uid=base["uid"],
    tags=["xzss", "inference"],
    schemaVersion=39,
    timezone="browser",
    refresh="5s",
    time={"from": "now-30m", "to": "now"},
    panels=[],
    version=4,
    editable=True,
    graphTooltip=1,
    description="RTX PRO 5000 × 8  ·  NemoChonk TP4 × PP2  ·  Qwen3 Embedding / Reranker / ASR  ·  模型速率及分位数按 5 分钟统计。GPU 曲线跟随右上角时间范围，按采样区间保留峰值。空白或 — 表示无样本。",
)


def panel(x, y, w, h, title, kind, items, desc="", **kwargs):
    defaults = dict(noValue="—", color=dict(mode="palette-classic"), **kwargs)
    p = dict(
        id=len(d["panels"]) + 1,
        title=title,
        type=kind,
        description=desc,
        datasource=ds,
        gridPos=dict(x=x, y=y, w=w, h=h),
        targets=[],
        options={},
        fieldConfig=dict(defaults=defaults, overrides=[]),
    )
    d["panels"].append(p)
    for i, (label, expr, *fmt) in enumerate(items):
        ref = chr(i + 65)
        p["targets"].append(
            dict(
                refId=ref,
                datasource=ds,
                expr=expr,
                instant=kind != "timeseries",
                range=kind == "timeseries",
                legendFormat=label,
                editorMode="code",
            )
        )
        if fmt:
            props = dict(
                unit=fmt[0],
                decimals=fmt[1],
                color=dict(mode="fixed", fixedColor=fmt[2]),
            )
            if len(fmt) > 3:
                props.update(
                    color=dict(mode="thresholds"),
                    thresholds=dict(
                        mode="absolute",
                        steps=[dict(value=v, color=c) for v, c in fmt[3]],
                    ),
                )
            p["fieldConfig"]["overrides"].append(
                dict(
                    matcher=dict(id="byFrameRefID", options=ref),
                    properties=[dict(id=k, value=v) for k, v in props.items()],
                )
            )
    if kind == "stat":
        p["options"] = dict(
            reduceOptions=dict(calcs=["lastNotNull"], fields="", values=False),
            orientation="vertical",
            textMode="value" if len(items) == 1 else "value_and_name",
            colorMode="value",
            graphMode="none",
            justifyMode="center",
            wideLayout=False,
            text=dict(valueSize=26 if len(items) == 1 else 14, titleSize=11),
        )
    return p


G = "#55D4AB"
B = "#72ACFF"
C = "#5CD2ED"
L = "#BCA3FF"
O = "#FFBB68"
R = "#FF687A"


def limit(lo, hi):
    return [(None, G), (lo, O), (hi, R)]


def ready(n):
    return [(None, R), (n, G)]


v = '{job="vllm"}'
e = '{backend="embedding"}'
r = '{backend="reranker"}'
a = '{backend="asr_realtime"}'


def rate(m, j):
    return "sum(rate(vllm:" + m + j + "[5m]))"


def count(m, j):
    return "sum(vllm:" + m + j + ")"


def pct(m, j):
    return (
        "histogram_quantile(0.95,sum by(le)(rate(vllm:"
        + m
        + "_seconds_bucket"
        + j
        + "[5m]))) * 1000"
    )


def per(m, n, j):
    return rate(m, j) + " / " + rate(n, j)


def pair(j):
    return [
        ("运行", count("num_requests_running", j), "short", 0, B),
        ("排队", count("num_requests_waiting", j), "short", 0, G, limit(1, 5)),
    ]


def p95(j):
    return ("P95", pct("e2e_request_latency", j), "ms", 1, L)


def tok(j):
    return ("输入 tok/s", rate("prompt_tokens_total", j), "short", 1, C)


def gpu(k):
    return "DCGM_FI_DEV_" + k + '{job="dcgm"}'


for i, (title, expr, unit, n, col, steps, desc) in enumerate(
    [
        (
            "就绪后端  /  5",
            "sum(xz_backend_ready) or vector(0)",
            "short",
            0,
            G,
            ready(5),
            "网关聚合健康检查。ASR 文件与实时分开计数。探针无响应时保守记为 0。",
        ),
        (
            "在线 GPU  /  8",
            "count(" + gpu("GPU_UTIL") + ") or vector(0)",
            "short",
            0,
            G,
            ready(8),
            "DCGM 有利用率样本的 GPU 数",
        ),
        (
            "显存余量 · 最低",
            "min(" + gpu("FB_FREE") + ") / 1024",
            "suffix:GiB",
            1,
            G,
            [(None, R), (4, O), (8, G)],
            "所有卡中最小剩余显存",
        ),
        (
            "整机 GPU 功耗",
            "sum(" + gpu("POWER_USAGE") + ") / 1000",
            "suffix:kW",
            2,
            C,
            [(None, C)],
            "八卡功率之和，不含 CPU",
        ),
        (
            "推理错误 · 5m",
            'sum(increase(vllm:request_success_total{finished_reason="error"}[5m])) + (sum(increase(xz_file_requests_total{status="5xx"}[5m])) or vector(0))',
            "short",
            0,
            G,
            limit(1, 3),
            "vLLM 引擎 error 结束次数估计，加文件 ASR 5xx，不含客户端断开和网关拒绝",
        ),
        (
            "Xid 变化 · 6h",
            "sum(changes(" + gpu("XID_ERRORS") + "[6h]))",
            "short",
            0,
            G,
            limit(1, 1),
            "DCGM 最近 Xid 代码变更数。同码重复不会递增，非错误总次数。",
        ),
    ]
):
    panel(i * 4, 0, 4, 3, title, "stat", [(title, expr, unit, n, col, steps)], desc)


def ok(name, label="就绪"):
    return (label, 'xz_backend_ready{backend="' + name + '"}', "short", 0, G, ready(1))


def rpm(j):
    return ("条/s", rate("e2e_request_latency_seconds_count", j), "short", 1, C)


panel(
    0,
    3,
    8,
    3,
    "01    NemoChonk Flash 422B     /     GPU 0–7",
    "stat",
    [
        ok("chat"),
        *pair(v),
        ("输出 tok/s", rate("generation_tokens_total", v), "short", 1, C),
        ("TTFT P95", pct("time_to_first_token", v), "ms", 1, L),
        ("KV", count("kv_cache_usage_perc", v), "percentunit", 1, G, limit(0.8, 0.94)),
    ],
    "TP4 × PP2，MTP3。运行和排队为当前值，速率及分位数采用最近 5 分钟。P95 为桶内插值估算，特别长的请求可能落在 160–640 秒同一桶，请勿当作实测最大值。",
)
for x, j, title, b in [
    (8, e, "02    Embed 8B   /   0–3", "embedding"),
    (13, r, "03    Rerank 4B   /   4–5", "reranker"),
]:
    panel(
        x,
        3,
        5,
        3,
        title,
        "stat",
        [ok(b), *pair(j), rpm(j), p95(j)],
        "两副本合计，按引擎中的文本或文档对计数。P95 为引擎端耗时估计，非整批 HTTP 时间。",
    )
panel(
    18,
    3,
    6,
    3,
    "04    ASR 1.7B   /   实时 6  ·  文件 7",
    "stat",
    [
        ok("asr_realtime", "实时"),
        ok("asr", "文件"),
        ("连接", "sum(vllm:websocket_connections_active" + a + ")", "short", 0, C),
        pair(a)[1],
        ("文件/分", "sum(rate(xz_file_requests_total[5m])) * 60", "short", 1, B),
        p95(a),
    ],
    "实时和文件分别显示就绪状态，1 为正常。文件/min 来自文件 ASR 请求日志。连接为实时 WebSocket 数，排队和 P95 按实时识别引擎分段统计，不包含等待音频时间。P95 为直方图估算。主模型忙时暂停额外预览。",
)


def series(x, w, title, items, unit, desc=""):
    p = panel(x, 6, w, 5, title, "timeseries", items, desc, unit=unit, min=0)
    f = p["fieldConfig"]["defaults"]
    f["custom"] = dict(
        drawStyle="line",
        lineInterpolation="linear",
        fillOpacity=12,
        lineWidth=2,
        showPoints="never",
        spanNulls=False,
    )
    p["options"] = dict(
        legend=dict(displayMode="list", placement="bottom", showLegend=True),
        tooltip=dict(mode="multi", sort="desc"),
    )


series(
    0, 6, "主模型   /   token 间隔 P95", [("ITL", pct("inter_token_latency", v))], "ms"
)
series(
    6,
    6,
    "复用效率   /   主模型",
    [
        ("前缀命中", per("prefix_cache_hits_total", "prefix_cache_queries_total", v)),
        (
            "MTP 接受",
            per(
                "spec_decode_num_accepted_tokens_total",
                "spec_decode_num_draft_tokens_total",
                v,
            ),
        ),
    ],
    "percentunit",
    "无查询或无草稿时不计算比率。",
)
series(
    12,
    6,
    "检索   /   输入 tok/s",
    [("Embed", tok(e)[1]), ("Rerank", tok(r)[1])],
    "short",
)
series(
    18,
    6,
    "实时语音   /   分段 P95",
    [
        ("首 token", pct("time_to_first_token", a)),
        ("分段", p95(a)[1]),
        (
            "预览首字",
            "histogram_quantile(0.95,sum by(le)(rate(xz_asr_preview_first_seconds_bucket[5m]))) * 1000",
        ),
        (
            "预览定稿",
            "histogram_quantile(0.95,sum by(le)(rate(xz_asr_preview_tail_seconds_bucket[5m]))) * 1000",
        ),
        (
            "文字变化间隔",
            "histogram_quantile(0.95,sum by(le)(rate(xz_asr_preview_gap_seconds_bucket[5m]))) * 1000",
        ),
    ],
    "ms",
    "首 token 和分段为引擎耗时。预览首字从收到首帧起计，定稿从收到 final 起计。文字变化间隔含停顿和定稿，去除重复文本。无预览流量时不画预览线。",
)
# Use the same color for a given device on every chart.
gpu_colors = [B, C, G, "#BEDB61", O, "#FF8B55", R, L]
gpu_metrics = [
    (0, 5, "GPU 负载", "GPU_UTIL", "percent", 100, 101, 102),
    (5, 5, "显存占用", "FB_USED", "suffix:GiB", 72, 64, 68),
    (10, 5, "显存读写负载", "MEM_COPY_UTIL", "percent", 100, 80, 95),
    (15, 4, "温度", "GPU_TEMP", "celsius", 100, 78, 85),
    (19, 5, "功耗", "POWER_USAGE", "watt", 400, 300, 360),
]
for x, w, title, metric, unit, mx, warn, crit in gpu_metrics:
    p = panel(
        x,
        11,
        w,
        7,
        title,
        "bargauge",
        [
            (
                "G" + str(i),
                gpu(metric).replace("}", ',gpu="' + str(i) + '"}')
                + (" / 1024" if metric == "FB_USED" else ""),
            )
            for i in range(8)
        ],
        "GPU 编号与上方模型分布对应。颜色阈值为观察提示，不触发告警。",
        min=0,
        max=mx,
        unit=unit,
        decimals=int(unit == "suffix:GiB"),
        thresholds=dict(
            mode="absolute",
            steps=[dict(value=t, color=c) for t, c in limit(warn, crit)],
        ),
    )
    p["fieldConfig"]["defaults"]["color"] = dict(mode="thresholds")
    p["options"] = dict(
        reduceOptions=dict(calcs=["lastNotNull"], fields="", values=False),
        orientation="horizontal",
        displayMode="basic",
        valueMode="color",
        showUnfilled=True,
        namePlacement="left",
        text=dict(titleSize=11, valueSize=11),
        minVizHeight=8,
        barSize="auto",
    )
# The bars above stay instant queries. A single range query per metric
# fetches all cards, retaining short bursts even at low chart resolution.
for x, w, title, metric, unit, mx, warn, crit in gpu_metrics:
    expr = "max by (gpu) (max_over_time(" + gpu(metric) + "[$__interval]))"
    if metric == "FB_USED":
        expr += " / 1024"
    p = panel(
        x, 18, w, 6, title + "  ·  历史", "timeseries",
        [("G{{gpu}}", expr)],
        "G0–G7 与上方卡号一致。每点为显示区间内的最高采样值，采集间隔 5 秒。"
        "悬停可对比八卡，点击图例可单独查看一张卡，拖选时间段可放大。",
        unit=unit, decimals=2 if metric == "FB_USED" else 0,
    )
    p["interval"] = "5s"
    p["maxDataPoints"] = 480
    custom = dict(
        drawStyle="line", lineInterpolation="linear", lineWidth=2,
        fillOpacity=0, showPoints="never", spanNulls=False,
        axisPlacement="auto", axisCenteredZero=False,
    )
    if unit == "percent":
        p["fieldConfig"]["defaults"].update(min=0, max=100)
    elif metric == "POWER_USAGE":
        p["fieldConfig"]["defaults"]["min"] = 0
    p["fieldConfig"]["defaults"]["custom"] = custom
    p["fieldConfig"]["overrides"] = [
        dict(
            matcher=dict(id="byName", options=f"G{i}"),
            properties=[dict(id="color", value=dict(mode="fixed", fixedColor=color))],
        )
        for i, color in enumerate(gpu_colors)
    ]
    p["options"] = dict(
        legend=dict(displayMode="list", placement="bottom", showLegend=True),
        tooltip=dict(mode="multi", sort="desc"),
    )


if __name__ == "__main__":
    for p in d["panels"]:
        for t in p["targets"]:
            q = t["expr"]
            history = "$__interval" in q
            params = dict(query=q.replace("$__interval", "5s"))
            if history:
                end = int(time.time()) // 5 * 5
                params.update(start=end - 1800, end=end, step=5)
            api = "query_range" if history else "query"
            url = "http://localhost:19090/api/v1/" + api
            with urllib.request.urlopen(
                url + "?" + urllib.parse.urlencode(params), timeout=10
            ) as response:
                seriesdata = json.load(response)["data"]["result"]
            if history:
                assert {s["metric"]["gpu"] for s in seriesdata} == set("01234567")
                assert len(seriesdata) == 8 and all(len(s["values"]) > 1 for s in seriesdata)
                continue
            if not seriesdata and "xz_asr_preview" in q:
                continue
            assert len(seriesdata) == 1, (q, len(seriesdata))
    print("validated", len(d["panels"]), sum(len(p["targets"]) for p in d["panels"]))
    output.write_text(json.dumps(d, ensure_ascii=False, indent=2))
