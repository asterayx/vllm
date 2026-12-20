"""WebSocket transport proxy for the native vLLM realtime endpoint."""

import asyncio

from fastapi import APIRouter, WebSocket
from starlette.responses import Response
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

router = APIRouter()
UPSTREAM = 'ws://127.0.0.1:8007/v1/realtime'
HANDSHAKE_HEADERS = {
    'host', 'connection', 'upgrade', 'sec-websocket-key',
    'sec-websocket-version', 'sec-websocket-extensions', 'sec-websocket-protocol',
}


def close_code(code):
    return code if 1000 <= code < 5000 and code not in (1004, 1005, 1006, 1015) else 1001


@router.websocket('/v1/realtime')
async def realtime(client: WebSocket):
    target = getattr(client.app.state, 'realtime_upstream', UPSTREAM)
    if client.url.query:
        target += '?' + client.url.query
    headers = [(key, value) for key, value in client.headers.items()
               if key.lower() not in HANDSHAKE_HEADERS]
    accepted = False
    try:
        async with connect(target, additional_headers=headers,
                           subprotocols=client.scope.get('subprotocols') or None,
                           proxy=None, compression=None, max_size=None,
                           max_queue=16, open_timeout=10, ping_interval=None) as native:
            await client.accept(subprotocol=native.subprotocol)
            accepted = True

            async def to_native():
                while True:
                    message = await client.receive()
                    if message['type'] == 'websocket.disconnect':
                        await native.close(code=close_code(message.get('code', 1000)))
                        return
                    if message.get('text') is not None:
                        await native.send(message['text'])
                    elif message.get('bytes') is not None:
                        await native.send(message['bytes'])

            async def to_client():
                try:
                    async for message in native:
                        if isinstance(message, str):
                            await client.send_text(message)
                        else:
                            await client.send_bytes(message)
                finally:
                    await client.close(code=close_code(native.close_code or 1000),
                                       reason=native.close_reason or '')

            tasks = [asyncio.create_task(to_native()), asyncio.create_task(to_client())]
            try:
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    error = task.exception()
                    if error and not isinstance(error, (ConnectionClosed, WebSocketDisconnect, RuntimeError)):
                        raise error
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    except InvalidStatus as error:
        if not accepted:
            response = error.response
            if 500 <= response.status_code < 600:
                client.app.state.business_5xx.labels("asr_realtime", "upstream").inc()
            excluded = HANDSHAKE_HEADERS | {'content-length', 'transfer-encoding'}
            await client.send_denial_response(Response(
                content=bytes(response.body), status_code=response.status_code,
                headers={k: v for k, v in response.headers.items() if k.lower() not in excluded}))
    except (OSError, TimeoutError):
        if not accepted:
            client.app.state.business_5xx.labels('asr_realtime', 'gateway').inc()
            await client.send_denial_response(Response('Realtime backend unavailable', status_code=503))
    except (ConnectionClosed, WebSocketDisconnect, RuntimeError):
        pass
