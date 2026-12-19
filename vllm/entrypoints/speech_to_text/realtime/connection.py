# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import os
import time
import contextlib
import json
from collections.abc import AsyncGenerator
from http import HTTPStatus
from uuid import uuid4

import numpy as np
import pybase64 as base64
from fastapi import WebSocket
from starlette.websockets import WebSocketDisconnect

from vllm import envs
from vllm.entrypoints.serve.engine.protocol import ErrorResponse, UsageInfo
from vllm.entrypoints.serve.exception_handling.utils import sanitize_message
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger

from .protocol import (
    ErrorEvent,
    InputAudioBufferAppend,
    InputAudioBufferCommit,
    SessionCreated,
    SessionUpdate,
    TranscriptionDelta,
    TranscriptionDone,
)
from .serving import OpenAIServingRealtime

logger = init_logger(__name__)


class RealtimeConnection:
    """Manages WebSocket lifecycle and state for realtime transcription.

    This class handles:
    - WebSocket connection lifecycle (accept, receive, send, close)
    - Event routing (session.update, append, commit)
    - Audio buffering via asyncio.Queue
    - Generation task management
    - Error handling and cleanup
    """

    def __init__(self, websocket: WebSocket, serving: OpenAIServingRealtime):
        self.websocket = websocket
        self.connection_id = f"ws-{uuid4()}"
        self.serving = serving
        self.audio_queue: asyncio.Queue[np.ndarray | None] = asyncio.Queue()
        self.generation_task: asyncio.Task | None = None
        self.request_id: str | None = None

        self._is_connected = False
        self._is_model_validated = False
        self._chunk_duration_ms: int | None = None

        self._opus = None
        self._rolling = False
        self._preview = False
        self._enhanced = False
        self._final_sent = False
        self._max_audio_filesize_mb = envs.VLLM_MAX_AUDIO_CLIP_FILESIZE_MB

    async def handle_connection(self):
        """Main connection loop."""
        await self.websocket.accept()
        logger.debug("WebSocket connection accepted: %s", self.connection_id)
        self._is_connected = True

        # Send session created event
        await self.send(SessionCreated())

        try:
            while True:
                message = await self.websocket.receive_text()
                try:
                    event = json.loads(message)
                    await self.handle_event(event)
                except json.JSONDecodeError:
                    await self.send_error("Invalid JSON", "invalid_json")
                except Exception as e:
                    logger.exception("Error handling event: %s", e)
                    await self.send_error(sanitize_message(str(e)), "processing_error")
        except WebSocketDisconnect:
            logger.debug("WebSocket disconnected: %s", self.connection_id)
            self._is_connected = False
        except Exception as e:
            logger.exception("Unexpected error in connection: %s", e)
        finally:
            await self.cleanup()

    def _check_model(self, model: str | None) -> None | ErrorResponse:
        if self.serving._is_model_supported(model):
            return None

        return self.serving.create_error_response(
            message=f"The model `{model}` does not exist.",
            err_type="NotFoundError",
            status_code=HTTPStatus.NOT_FOUND,
            param="model",
        )

    async def handle_event(self, event: dict):
        """Route events to handlers.

        Supported event types:
        - session.update: Configure model
        - input_audio_buffer.append: Add audio chunk to queue
        - input_audio_buffer.commit: Start transcription generation
        """
        event_type = event.get("type")
        if event_type == "session.update":
            logger.debug("Session updated: %s", event)
            cfg = dict(event)
            enhanced = "input_audio_format" in cfg or "transcription_mode" in cfg
            fmt = cfg.pop("input_audio_format", "pcm16")
            mode = cfg.pop("transcription_mode", "delta")
            if enhanced or self._enhanced:
                if self.generation_task and not self.generation_task.done():
                    return await self.send_error("Finish current utterance first", "invalid_event")
                if (fmt not in ("pcm16", "opus") or mode not in ("delta", "rolling", "preview")
                        or self.serving.model_cls.__name__ != "Qwen3ASRRealtimeGeneration"):
                    return await self.send_error("Unsupported ASR options", "invalid_event")
            session = SessionUpdate(**cfg)
            if mode == "preview" and session.chunk_duration_ms not in (None,5000):
                return await self.send_error("Preview requires 5000 ms final segments", "invalid_event")
            model = session.model
            if model is None:
                await self.send_error("Missing required field: model", "invalid_event")
                return
            err = self._check_model(model)
            if err is not None:
                await self.send_error(err.error.message, "model_not_found")
                return
            decoder = None
            if fmt == "opus":
                from .qwen_rolling import Opus
                decoder = Opus()
            self._opus = decoder
            self._enhanced = enhanced
            self._rolling = mode == "rolling"
            self._preview = mode == "preview"
            self._is_model_validated = True
            self._chunk_duration_ms = session.chunk_duration_ms
            if enhanced:
                await self.websocket.send_json({
                    "type": "session.updated", "model": model,
                    "input_audio_format": fmt, "transcription_mode": mode,
                    "chunk_duration_ms": self._chunk_duration_ms or 5000,
                })
        elif event_type == "input_audio_buffer.append":
            if self._enhanced and (self._final_sent or not self.generation_task
                                   or self.generation_task.done()):
                return await self.send_error("Start an utterance first", "invalid_event")
            try:
                if self._opus:
                    audio_bytes = self._opus.decode(event.get("packets"))
                else:
                    append_event = InputAudioBufferAppend(**event)
                    audio_bytes = base64.b64decode(append_event.audio)
                # Convert PCM16 bytes to float32 numpy array
                audio_array = (
                    np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
                    / 32768.0
                )

                if len(audio_array) / 1024**2 > self._max_audio_filesize_mb:
                    raise VLLMValidationError(
                        "Maximum file size exceeded",
                        parameter="audio_filesize_mb",
                        value=len(audio_array) / 1024**2,
                    )
                if len(audio_array) == 0:
                    raise VLLMValidationError("Can't process empty audio.")

                # Put audio chunk in queue
                if self._enhanced:
                    if len(audio_array) > 80000:
                        raise ValueError("Enhanced frames are limited to 5 seconds")
                    if self._preview and self.first_pcm is None:
                        self.first_pcm = time.monotonic()
                    await self.audio_queue.put(audio_array)
                else:
                    self.audio_queue.put_nowait(audio_array)

            except Exception as e:
                logger.error("Failed to decode audio: %s", e)
                await self.send_error("Invalid audio data", "invalid_audio")

        elif event_type == "input_audio_buffer.commit":
            if not self._is_model_validated:
                err_msg = (
                    "Model not validated. Make sure to validate the"
                    " model by sending a session.update event."
                )
                await self.send_error(
                    err_msg,
                    "model_not_validated",
                )
                return

            commit_event = InputAudioBufferCommit(**event)
            # final signals that the audio is finished
            if self._enhanced:
                active = bool(self.generation_task and not self.generation_task.done())
                if active != commit_event.final or (commit_event.final and self._final_sent):
                    return await self.send_error("Invalid commit order", "invalid_event")
                self._final_sent = commit_event.final
            if commit_event.final:
                if self._preview:
                    self.final_pcm = time.monotonic()
                await self.audio_queue.put(None)
            else:
                await self.start_generation()
        else:
            await self.send_error(f"Unknown event type: {event_type}", "unknown_event")

    async def audio_stream_generator(self) -> AsyncGenerator[np.ndarray, None]:
        """Generator that yields audio chunks from the queue."""
        while True:
            audio_chunk = await self.audio_queue.get()
            if audio_chunk is None:  # Sentinel value to stop
                break
            yield audio_chunk

    async def start_generation(self):
        """Start the transcription generation task."""
        if self.generation_task is not None and not self.generation_task.done():
            logger.warning("Generation already in progress, ignoring commit")
            return

        # Create audio stream generator
        audio_stream = self.audio_stream_generator()
        if self._enhanced:
            self.audio_queue = asyncio.Queue(maxsize=512)
        if self._preview:
            from .qwen_preview import Preview
            self.first_pcm = None
            if os.path.exists(os.environ.get("XZ_ASR_DRAFT_SOCKET", "")):
                from .qwen_continuous import ContinuousPreview
                self.view = ContinuousPreview(self)
            else:
                self.view = Preview(self)
            audio_stream = self.view.tap(audio_stream)
        if self._rolling:
            from .qwen_rolling import rolling
            self.generation_task = asyncio.create_task(
                rolling(self, audio_stream, self._chunk_duration_ms or 5000)
            )
            return
        input_stream = asyncio.Queue[list[int]]()

        # Transform to StreamingInput generator
        streaming_input_gen = self.serving.transcribe_realtime(
            audio_stream, input_stream, chunk_duration_ms=self._chunk_duration_ms
        )

        # Start generation task
        self.generation_task = asyncio.create_task(
            self._run_generation(streaming_input_gen, input_stream)
        )

    async def _run_generation(
        self,
        streaming_input_gen: AsyncGenerator,
        input_stream: asyncio.Queue[list[int]],
    ):
        """Run the generation and stream results back to the client.

        This method:
        1. Creates sampling parameters from session config
        2. Passes the streaming input generator to engine.generate()
        3. Streams transcription.delta events as text is generated
        4. Sends final transcription.done event with usage stats
        5. Feeds generated token IDs back to input_stream for next iteration
        6. Cleans up the audio queue
        """
        request_id = f"rt-{self.connection_id}-{uuid4()}"
        self.request_id = request_id
        full_text = ""

        prompt_token_ids_len: int = 0
        completion_tokens_len: int = 0

        try:
            # Create sampling params
            from vllm.sampling_params import RequestOutputKind, SamplingParams

            sampling_params = SamplingParams.from_optional(
                temperature=0.0,
                max_tokens=self.serving.model_cls.realtime_max_tokens,
                output_kind=RequestOutputKind.DELTA,
                skip_clone=True,
            )

            # Qwen sends complete prompts per audio segment. Reusing a
            # resumable request also feeds earlier transcripts back into it.
            independent = self.serving.model_cls.__name__ == "Qwen3ASRRealtimeGeneration"

            async def generate_segments():
                nonlocal prompt_token_ids_len
                async for segment in streaming_input_gen:
                    if not self._is_connected:
                        return
                    self.request_id = f"{request_id}-{uuid4()}"
                    counted = False
                    async for result in self.serving.engine_client.generate(
                        prompt=segment.prompt,
                        sampling_params=sampling_params.clone(),
                        request_id=self.request_id,
                    ):
                        if not counted and result.prompt_token_ids:
                            prompt_token_ids_len += len(result.prompt_token_ids)
                            counted = True
                        yield result
                    if self._preview:
                        await self.view.commit(full_text)
                    self.request_id = None

            if independent:
                self.request_id = None
                result_gen = generate_segments()
            else:
                result_gen = self.serving.engine_client.generate(
                    prompt=streaming_input_gen,
                    sampling_params=sampling_params,
                    request_id=request_id,
                )

            # Stream results back to client as they're generated
            async for output in result_gen:
                if output.outputs and len(output.outputs) > 0:
                    if not prompt_token_ids_len and output.prompt_token_ids:
                        prompt_token_ids_len = len(output.prompt_token_ids)

                    delta = output.outputs[0].text
                    full_text += delta

                    # append output to input
                    if not independent:
                        input_stream.put_nowait(list(output.outputs[0].token_ids))
                    if self._preview:
                        await self.view.head(full_text)
                    else:
                        await self.send(TranscriptionDelta(delta=delta))

                    completion_tokens_len += len(output.outputs[0].token_ids)

                if not self._is_connected:
                    # finish because websocket connection was killed
                    break

            usage = UsageInfo(
                prompt_tokens=prompt_token_ids_len,
                completion_tokens=completion_tokens_len,
                total_tokens=prompt_token_ids_len + completion_tokens_len,
            )

            # Send final completion event
            if self._preview:
                await self.view.finish(usage)
            else:
                await self.send(TranscriptionDone(text=full_text, usage=usage))

            # Clear queue for next utterance
            while not self.audio_queue.empty():
                self.audio_queue.get_nowait()

        except Exception as e:
            logger.exception("Error in generation: %s", e)
            # The socket may already be closed; nothing more we can do.
            with contextlib.suppress(Exception):
                await self.send_error(sanitize_message(str(e)), "processing_error")

        finally:
            if self._preview and hasattr(self.view, "invalidate"):
                self.view.invalidate()

    async def send(
        self, event: SessionCreated | TranscriptionDelta | TranscriptionDone
    ):
        """Send event to client."""
        data = event.model_dump_json()
        await self.websocket.send_text(data)

    async def send_error(self, message: str, code: str | None = None):
        """Send error event to client."""
        error_event = ErrorEvent(error=message, code=code)
        await self.websocket.send_text(error_event.model_dump_json())

    async def cleanup(self):
        """Cleanup resources."""
        # Signal audio stream to stop
        with contextlib.suppress(asyncio.QueueFull):
            self.audio_queue.put_nowait(None)

        # Abort the engine request. Cancelling the asyncio task alone does NOT
        # abort the underlying engine request: a request parked in the
        # VAD-waiting state keeps occupying a slot and generating into a now
        # dead websocket (an orphaned request that never frees and starves
        # other streams). Aborting also unblocks the generation task, which is
        # otherwise stuck awaiting the next engine output.
        if self.request_id is not None:
            try:
                await self.serving.engine_client.abort(self.request_id)
            except Exception:
                logger.exception("Failed to abort request %s", self.request_id)
            self.request_id = None

        # Cancel the generation task if still running, and await it so the
        # cancellation (and any generator cleanup) actually completes.
        if self.generation_task and not self.generation_task.done():
            self.generation_task.cancel()
            try:
                await self.generation_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.exception("Error awaiting cancelled generation task")

        logger.debug("Connection cleanup complete: %s", self.connection_id)

