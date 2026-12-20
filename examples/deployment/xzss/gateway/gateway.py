"""XZSS gateway. Health GETs never borrow inference connections."""
import asyncio
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CollectorRegistry, Counter, generate_latest
from prometheus_client.exposition import CONTENT_TYPE_LATEST
from starlette.background import BackgroundTask

from native_realtime_proxy import router as realtime_router

BACKENDS = {'chat': 18000, 'embedding': 8004, 'reranker': 8005, 'asr': 8006,
            'asr_realtime': 8007}
HOP_HEADERS = {'host', 'connection', 'keep-alive', 'proxy-authenticate',
               'proxy-authorization', 'te', 'trailer', 'transfer-encoding', 'upgrade'}

REGISTRY = CollectorRegistry()
HEALTH = Counter(
    "xz_gateway_health_failures", "Failed health checks by stage.",
    ["backend", "stage"], registry=REGISTRY,
)
CAUSES = Counter(
    "xz_gateway_health_errors", "Health check failure causes.",
    ["backend", "reason"], registry=REGISTRY,
)
BUSINESS = Counter(
    "xz_gateway_business_5xx", "HTTP inference or WebSocket handshake 5xx.",
    ["backend", "source"], registry=REGISTRY,
)
for backend in BACKENDS:
    for stage in ("first", "retry", "final"):
        HEALTH.labels(backend, stage)
    for source in ("upstream", "gateway"):
        BUSINESS.labels(backend, source)


@asynccontextmanager
async def lifespan(app):
    # Backends close idle connections after 5s. Probes run every 5s.
    async with (
        httpx.AsyncClient(
            timeout=httpx.Timeout(900, connect=10), trust_env=False,
            limits=httpx.Limits(max_connections=128, keepalive_expiry=2.0),
        ) as client,
        httpx.AsyncClient(
            timeout=1.25, trust_env=False,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=0),
        ) as probes,
    ):
        app.state.client = client
        app.state.probes = probes
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
app.include_router(realtime_router)
app.state.business_5xx = BUSINESS


@app.get("/_xz/gateway/metrics")
async def metrics(request: Request):
    if request.client is None or request.client.host not in ("127.0.0.1", "::1"):
        return Response(status_code=404)
    return Response(generate_latest(REGISTRY), headers={"Content-Type": CONTENT_TYPE_LATEST})


async def healthy(client, name):
    url = f"http://127.0.0.1:{BACKENDS[name]}/health"
    for stage in ("first", "retry"):
        retryable = False
        try:
            # Both attempts together fit inside the telemetry probe's 3s deadline.
            async with asyncio.timeout(1.25):
                response = await client.get(url)
            if response.is_success:
                return True
            reason = "status"
        except httpx.PoolTimeout:
            reason = "pool"
        except (httpx.NetworkError, httpx.RemoteProtocolError,
                httpx.TimeoutException, TimeoutError) as exc:
            reason = type(exc).__name__
            retryable = True
        except httpx.HTTPError:
            reason = "other"
        CAUSES.labels(name, reason).inc()
        HEALTH.labels(name, stage).inc()
        if not retryable:
            break
    HEALTH.labels(name, "final").inc()
    return False


@app.get("/health")
async def health(request: Request):
    names = list(BACKENDS)
    values = await asyncio.gather(
        *(healthy(request.app.state.probes, name) for name in names)
    )
    ok = all(values)
    return JSONResponse(
        {"status": "ok" if ok else "degraded",
         "services": {name: "ok" if v else "unavailable" for name, v in zip(names, values)}},
        status_code=200 if ok else 503,
    )


async def fetch(request, name, path):
    try:
        response = await request.app.state.client.get(
            f"http://127.0.0.1:{BACKENDS[name]}{path}", timeout=10)
        response.raise_for_status()
        return response.json()
    except (httpx.HTTPError, ValueError):
        return None



@app.get('/v1/models')
async def models(request: Request):
    values = await asyncio.gather(*(fetch(request, name, '/v1/models') for name in BACKENDS if name != 'asr_realtime'))
    if any(value is None for value in values):
        return JSONResponse({'error': {'message': 'A model service is unavailable',
                                       'type': 'service_unavailable'}}, status_code=503)
    return {'object': 'list', 'data': [row for value in values for row in value['data']]}


@app.get('/v1/realtime')
async def realtime_requires_websocket():
    return JSONResponse({'error': {'message': 'Use a WebSocket connection for realtime transcription',
                                   'type': 'websocket_required'}}, status_code=426)


@app.api_route('/{path:path}', methods=['GET', 'POST', 'PUT', 'PATCH', 'DELETE', 'OPTIONS', 'HEAD'])
async def proxy(path: str, request: Request):
    if path.startswith('v1/audio/'):
        name = 'asr'
    elif path in ('v1/embeddings', 'embeddings', 'v1/embed', 'embed'):
        name = 'embedding'
    elif path in ('rerank', 'v1/rerank', 'v2/rerank', 'score', 'v1/score'):
        name = 'reranker'
    else:
        name = 'chat'
    target = httpx.URL(f'http://127.0.0.1:{BACKENDS[name]}/{path}').copy_with(query=request.url.query.encode())
    headers = [(k, v) for k, v in request.headers.items() if k.lower() not in HOP_HEADERS]
    upstream = request.app.state.client.build_request(request.method, target,
                                                       headers=headers, content=request.stream())
    # Do not count health, model discovery or metrics as inference.
    business = request.method == "POST" and path not in ("health", "metrics", "v1/models")
    try:
        response = await request.app.state.client.send(upstream, stream=True)
    except httpx.RequestError:
        if business:
            BUSINESS.labels(name, 'gateway').inc()
        return JSONResponse({'error': {'message': 'Model service is unavailable',
                                       'type': 'service_unavailable'}}, status_code=502)
    if business and response.is_server_error:
        BUSINESS.labels(name, 'upstream').inc()
    output_headers = {k: v for k, v in response.headers.items() if k.lower() not in HOP_HEADERS}
    return StreamingResponse(response.aiter_raw(), status_code=response.status_code,
                             headers=output_headers, background=BackgroundTask(response.aclose))
