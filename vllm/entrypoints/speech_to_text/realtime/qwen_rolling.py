"""Opt-in Qwen realtime snapshots. Keep legacy delta sessions unchanged."""
import asyncio
import base64
import ctypes as C
import re
from uuid import uuid4

import numpy as np

from vllm.logger import init_logger
from vllm.renderers.inputs.preprocess import parse_model_prompt
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.tokenizers import cached_tokenizer_from_config

logger = init_logger(__name__)


class Opus:
    """One 16 kHz mono decoder per stream, 20 ms raw packets."""
    def __init__(self):
        lib = C.CDLL("libopus.so.0")
        lib.opus_decoder_get_size.argtypes = [C.c_int]
        lib.opus_decoder_init.argtypes = [C.c_void_p, C.c_int, C.c_int]
        lib.opus_decode.argtypes = [C.c_void_p, C.c_char_p, C.c_int,
                                    C.c_void_p, C.c_int, C.c_int]
        self.lib = lib
        self.state = C.create_string_buffer(lib.opus_decoder_get_size(1))
        if lib.opus_decoder_init(self.state, 16000, 1):
            raise ValueError("Opus initialization failed")

    def decode(self, packets):
        if not isinstance(packets, list) or not 1 <= len(packets) <= 10:
            raise ValueError("Expected 1-10 packets")
        # libopus state is contiguous and copyable. Commit only valid batches.
        state = C.create_string_buffer(self.state.raw, len(self.state))
        pcm = C.create_string_buffer(640)
        data = bytearray()
        for packet in packets:
            if not isinstance(packet, str) or not 1 <= len(packet) <= 1700:
                raise ValueError("Invalid packet size")
            raw = base64.b64decode(packet, validate=True)
            if not raw or len(raw) > 1275 or raw[0] & 4 or raw.startswith((b"OggS", b"OpusHead")):
                raise ValueError("Expected mono raw Opus")
            if self.lib.opus_decode(state, raw, len(raw), pcm, 320, 0) != 320:
                raise ValueError("Expected 20 ms Opus")
            data.extend(pcm.raw)
        self.state = state
        return data


async def windows(stream, step):
    # Reuse the audio from the start of the current window. Bound compute
    # and encoder input even if the client never sends a VAD boundary.
    limit = (30 * 16000 // step) * step
    buf = np.empty(limit, dtype=np.float32)
    used = 0
    async for chunk in stream:
        while len(chunk):
            n = min(len(chunk), step - used % step)
            buf[used:used+n] = chunk[:n]
            used += n
            chunk = chunk[n:]
            if used % step == 0:
                yield buf[:used].copy(), used == limit
                if used == limit:
                    used = 0
    if used % step:
        yield buf[:used].copy(), True


async def rolling(conn, stream, ms):
    try:
        svc = conn.serving
        tok = cached_tokenizer_from_config(svc.model_config)
        audio = svc.model_cls.get_placeholder_str("audio", 0)
        template = f"<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{audio}<|im_end|>\n<|im_start|>assistant\n"
        base = tok.encode(template, add_special_tokens=False)
        fixed = raw = text = ""
        scope = str(uuid4())
        from .qwen_windows import partition
        fallback = False
        index = rev = prompt_count = generated = 0
        async for wave, boundary in windows(stream, ms * 16):
            # Qwen streaming prefix policy: two unfixed chunks, five tokens
            # of rollback thereafter. Never split a multibyte character.
            prefix = ""
            if index >= 2:
                ids = tok.encode(raw, add_special_tokens=False)[:-5]
                while ids:
                    prefix = tok.decode(ids)
                    if "\ufffd" not in prefix:
                        break
                    ids.pop()
                    prefix = ""
            prompt = {"prompt_token_ids": base + tok.encode(prefix, add_special_tokens=False),
                      "multi_modal_data": {"audio": wave}}
            parsed = parse_model_prompt(svc.model_config, prompt)
            (inp,) = await svc.renderer.render_cmpl_async([parsed])
            if not fallback:
                partition(inp, scope)
            inp["cache_salt"] = scope
            conn.request_id = f"rt-{conn.connection_id}-{uuid4()}"
            params = SamplingParams(temperature=0.0, max_tokens=384,
                                    output_kind=RequestOutputKind.FINAL_ONLY)
            result = None
            async for out in svc.engine_client.generate(
                prompt=inp, sampling_params=params, request_id=conn.request_id
            ):
                result = out
            conn.request_id = None
            if not result or not result.outputs:
                raise RuntimeError("No transcription result")
            part = result.outputs[0]
            prompt_count += len(result.prompt_token_ids or [])
            generated += len(part.token_ids)
            if part.finish_reason == "length" or len(part.token_ids) >= 384:
                # Discard the bad prefix, disable the fast path until the next
                # piece, and rerun the current waveform from a clean prompt.
                fallback = True
                fresh = {"prompt_token_ids": base, "multi_modal_data": {"audio": wave}}
                (retry,) = await svc.renderer.render_cmpl_async(
                    [parse_model_prompt(svc.model_config, fresh)]
                )
                retry["cache_salt"] = str(uuid4())
                conn.request_id = f"rt-{conn.connection_id}-{uuid4()}"
                final = None
                async for out in svc.engine_client.generate(
                    prompt=retry, sampling_params=params.clone(), request_id=conn.request_id
                ):
                    final = out
                conn.request_id = None
                if not final or not final.outputs or final.outputs[0].finish_reason == "length":
                    raise RuntimeError("ASR retry exceeded token budget")
                part = final.outputs[0]
                prompt_count += len(final.prompt_token_ids or [])
                generated += len(part.token_ids)
                prefix = ""
                logger.warning("Recomputed ASR window after output limit")
            raw = prefix + part.text
            visible = re.sub(r"language\s+[^<]*?<asr_text>", "", raw).strip()
            text = fixed + visible
            index += 1
            rev += 1
            await conn.websocket.send_json({"type": "transcription.partial",
                                            "revision": rev, "text": text})
            if boundary:
                fallback = False
                fixed, raw, index = text, "", 0
                scope = str(uuid4())
        await conn.websocket.send_json({"type": "transcription.done", "text": text,
            "usage": {"prompt_tokens": prompt_count, "completion_tokens": generated,
                      "total_tokens": prompt_count + generated}})
    except Exception:
        logger.exception("Rolling ASR failed")
        if conn._is_connected:
            await conn.send_error("Rolling transcription failed", "processing_error")
