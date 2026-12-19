"""Local provisional ASR worker. SenseVoiceSmall by Alibaba Group / FunASR.
https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE
"""

import asyncio
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import struct
import sys
import numpy as np
import sherpa_onnx

WIDTH = 8


def recognize(recognizer, samples):
    wave = np.frombuffer(samples, dtype="<f4")
    if not np.isfinite(wave).all() or np.max(np.abs(wave)) < 0.001:
        return b""
    stream = recognizer.create_stream()
    stream.accept_waveform(16000, wave)
    recognizer.decode_stream(stream)
    return stream.result.text.strip().encode("utf-8")[:8192]


async def main(folder, socket):
    recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(folder / "model.int8.onnx"),
        tokens=str(folder / "tokens.txt"),
        num_threads=1,
        use_itn=True,
        provider="cpu",
    )
    pool = ThreadPoolExecutor(max_workers=WIDTH)
    loop = asyncio.get_running_loop()
    slots = asyncio.Semaphore(WIDTH)
    await loop.run_in_executor(
        pool, recognize, recognizer, np.full(8000, 0.002, dtype="<f4").tobytes()
    )

    async def client(reader, writer):
        try:
            if slots.locked():
                return
            async with slots:
                async with asyncio.timeout(0.15):
                    (n,) = struct.unpack("!I", await reader.readexactly(4))
                    if not 4000 <= n < 80000:
                        return
                    wave = await reader.readexactly(4 * n)
                result = await loop.run_in_executor(pool, recognize, recognizer, wave)
                writer.write(struct.pack("!I", len(result)) + result)
                await asyncio.wait_for(writer.drain(), 0.1)
        except (TimeoutError, OSError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    os.umask(0o177)
    server = await asyncio.start_unix_server(client, path=socket, backlog=16)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2]))
