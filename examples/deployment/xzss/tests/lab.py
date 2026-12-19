from bench import *
import subprocess as sp, shlex, socket, signal, contextlib, traceback

unit = {
    "r": "aux-qwen3-reranker",
    "e": "aux-qwen3-embedding",
    "t": "aux-qwen3-asr-realtime",
    "f": "aux-whisper-asr",
}
units = home / ".config/systemd/user"


def filename(k):
    return units / (unit[k] + ".service")


def setup(
    k,
    port=None,
    tp=None,
    seq=None,
    tok=None,
    mem=None,
    device=None,
    extra=None,
    limit=None,
    kv=None,
    graph=False,
    app=None,
):
    text = (X / ("orig" + k + ".service")).read_text()
    env = {}
    for l in text.splitlines():
        if l.startswith("Environment="):
            for pair in shlex.split(l.split("=", 1)[1]):
                a, b = pair.split("=", 1)
                env[a] = b
        if l.startswith("ExecStart="):
            args = shlex.split(l[10:])
        if l.startswith("WorkingDirectory="):
            cwd = l.split("=", 1)[1]
    for key, v in [
        ("--port", port),
        ("--tensor-parallel-size", tp),
        ("--max-num-seqs", seq),
        ("--max-num-batched-tokens", tok),
        ("--gpu-memory-utilization", mem),
    ]:
        if v is not None:
            args[args.index(key) + 1] = str(v)
    if k == "t" and seq:
        i = args.index("--compilation-config") + 1
        g = json.loads(args[i])
        g["cudagraph_capture_sizes"] = [v for v in (1, 2, 4, 8, 16) if v <= seq]
        args[i] = json.dumps(g)
    if limit:
        args[args.index("--max-model-len") + 1] = str(limit)
    if kv:
        if "--kv-cache-memory-bytes" in args:
            args[args.index("--kv-cache-memory-bytes") + 1] = str(kv)
        else:
            args += [
                "--kv-cache-memory-bytes",
                str(kv),
                "--no-enable-extensible-kv-cache",
            ]
    if device is not None:
        env["CUDA_VISIBLE_DEVICES"] = device
    if graph:
        args.remove("--enforce-eager")
    if extra:
        args += extra
    if app:
        args[args.index("asr_qwen:app")] = app + ":app"
        args += ["--app-dir", str(X)]
        env["PYTHONPATH"] = str(A) + ":" + env["PYTHONPATH"]
    return args, env, cwd


def free():
    return list(
        map(
            int,
            sp.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ]
            ).split(),
        )
    )


def used(p):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", p)) == 0


def ns(*cmd, log):
    sp.run(
        ["/usr/local/bin/nsys", *cmd],
        check=True,
        stdout=log,
        stderr=log,
        timeout=110,
        cwd=X,
    )


@contextlib.asynccontextmanager
async def instance(tag, k, profile=False, port=None, **kw):
    port = port or ports[k] + 10400
    assert not used(port)
    args, env, cwd = setup(k, port, **kw)
    if tag not in ("p30", "reference36"):
        env["PYTHONPATH"] = os.environ.get("XZ_ENGINE", str(X / "engine"))
        env["P36_TEST"] = tag
    gpu = list(map(int, env["CUDA_VISIBLE_DEVICES"].split(",")))
    info = {"args": args, "devices": gpu, "free0": free()}
    assert min(info["free0"][i] for i in gpu) > 13000
    name = "aux" + tag + k
    logfile = X / (tag + k + ".log")
    log = logfile.open("wb")
    opts = ["--session=" + name]
    if profile:
        args = [
            "/usr/local/bin/nsys",
            "launch",
            "--trace=cuda,nvtx",
            "--session-new=" + name,
            "--cuda-graph-trace=node",
            *args,
        ]
    await idle()
    say("start", name, port, gpu)
    proc = sp.Popen(
        args,
        cwd=cwd,
        env={**os.environ, **env, "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"},
        stdout=log,
        stderr=log,
        start_new_session=True,
    )
    started = False
    try:
        async with client() as c:
            for i in range(330):
                if proc.poll() is not None and (not profile or proc.returncode != 0):
                    raise RuntimeError("exited " + name)
                try:
                    if (
                        await c.get(url(port) + "/health", timeout=1)
                    ).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(1)
            else:
                raise RuntimeError("load timeout " + name)
        info["free1"] = free()
        say("ready", name, min(info["free1"][i] for i in gpu))
        if profile:
            ns(
                "start",
                *opts,
                "--sample=none",
                "--cpuctxsw=none",
                "--output=" + str(X / name),
                "--force-overwrite=true",
                log=log,
            )
            started = True
        yield port
        info["free2"] = free()
    finally:
        save("run" + tag + k, info)
        if profile:
            if started:
                try:
                    ns("stop", *opts, log=log)
                except Exception:
                    say("nsys stop failed", name)
            try:
                ns("shutdown", *opts, "--kill=sigterm", log=log)
            except Exception:
                pass
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(18)
            except sp.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(8)
        log.close()
        for i in range(30):
            if not used(port) and all(
                a >= b - 700 for a, b in zip(free(), info["free0"])
            ):
                break
            await asyncio.sleep(1)
        say("stopped", name)


async def profile(k):
    async with instance("p22", k, profile=True) as p:
        if k in "er":
            await test(k, p, "trace", True)
        else:
            await asr(k, p, "trace", True)


async def trial(tag, k, **kw):
    async with instance(tag, k, **kw) as p:
        out = await test(k, p, tag)
    return out


async def loop(spec):
    for tag, k, kw in spec:
        if Path("pause").exists():
            return
        try:
            await trial(tag, k, **kw)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    for k in sys.argv[1]:
        if Path("pause").exists():
            break
        try:
            asyncio.run(profile(k))
        except Exception:
            traceback.print_exc()
