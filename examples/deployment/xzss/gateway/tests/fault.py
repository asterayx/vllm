"""Run in a fresh Python process with the candidate gateway on PYTHONPATH."""
import asyncio
import collections
from contextlib import asynccontextmanager

import httpx
import gateway as g


@asynccontextmanager
async def fake():
    received = []
    actions = collections.deque()
    async def serve(reader, writer):
        head = await reader.readuntil(b"\r\n\r\n")
        received.append((writer.get_extra_info("peername"), head.split()[0]))
        action = actions.popleft()
        if action != "drop":
            writer.write(f"HTTP/1.1 {action} Test\r\nContent-Length: 2\r\n\r\nok".encode())
            await writer.drain()
        writer.close()
        await writer.wait_closed()
    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    async with server:
        yield server.sockets[0].getsockname()[1], actions, received


async def test():
    async with fake() as (port, actions, received), g.lifespan(g.app):
        g.BACKENDS = {"embedding": port}
        client = g.app.state.client
        probes = g.app.state.probes
        assert probes is not client
        assert client._transport._pool._keepalive_expiry == 2
        assert probes._transport._pool._max_keepalive_connections == 0
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=g.app),
                                     base_url="http://test") as c:
            for seq, status in [
                ([200], 200), (["drop", 200], 200),
                (["drop", "drop"], 503), ([503], 503),
                (["drop", 503], 503),
            ]:
                n = len(received)
                actions.extend(seq)
                r = await c.get("/health")
                assert r.status_code == status
                assert not actions and len(received) - n == len(seq)
                assert len({peer for peer, method in received[n:]}) == len(seq)
            for action, status in [("drop", 502), (503, 503), (400, 400), (200, 200)]:
                n = len(received)
                actions.append(action)
                r = await c.post("/v1/embeddings", json={"input": "test"})
                assert r.status_code == status and len(received) == n + 1
            assert all(m == b"POST" for peer, m in received[-4:])
            assert (await c.get("/v1/realtime")).status_code == 426
            actions.append(503)
            g.BACKENDS["chat"] = port
            assert (await c.get("/metrics")).status_code == 503
            assert not actions
            result = await c.get("/_xz/gateway/metrics")
            assert result.status_code == 200
            lines = result.text.splitlines()
            for stage, count in [("first", 4), ("retry", 2), ("final", 3)]:
                line = 'xz_gateway_health_failures_total{backend="embedding",stage="%s"} %d.0' % (stage, count)
                assert line in lines
            for src in ("gateway", "upstream"):
                assert 'xz_gateway_business_5xx_total{backend="embedding",source="%s"} 1.0' % src in lines
            print(*[l for l in lines if 'backend="embedding"' in l and '_total{' in l],sep="\n")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=g.app,client=("192.0.2.1", 1000)),
            base_url="http://test"
        ) as external:
            assert (await external.get("/_xz/gateway/metrics")).status_code == 404
    print("PASS fresh connection retry, no status retry, no business replay, distinct counters")
if __name__ == "__main__":
    asyncio.run(test())
