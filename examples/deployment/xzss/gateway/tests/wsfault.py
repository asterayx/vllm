import asyncio
from contextlib import asynccontextmanager
import httpx
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketDenialResponse
import gateway as g

with TestClient(g.app) as c:
    # Use a temporary loopback server returning an explicit handshake denial.
    import socket, threading
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        s.settimeout(5)
        g.app.state.realtime_upstream = f'ws://127.0.0.1:{s.getsockname()[1]}/v1/realtime'
        def reject():
            conn,_=s.accept()
            with conn:
                conn.recv(4096)
                conn.sendall(b'HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\n\r\n')
        th=threading.Thread(target=reject)
        th.start()
        def check(src):
            try:
                with c.websocket_connect('/v1/realtime'):
                    raise AssertionError("expected handshake denial")
            except WebSocketDenialResponse as exc:
                assert exc.status_code==503
            assert g.BUSINESS.labels("asr_realtime", src)._value.get()==1
        check("upstream")
        th.join()
    check("gateway")
    print("PASS handshake denial: upstream and unavailable counted separately")

async def slow():
    async def hang(request):
        await asyncio.sleep(4)
    async with httpx.AsyncClient(transport=httpx.MockTransport(hang)) as c:
        loop=asyncio.get_running_loop()
        t=loop.time()
        assert not await g.healthy(c,'embedding')
        dt=loop.time()-t
        assert 2.4<dt<3
        assert all(g.HEALTH.labels('embedding',s)._value.get()==1 for s in ['first','retry','final'])
        print('PASS blocked probe',round(dt,3),'seconds')
asyncio.run(slow())
