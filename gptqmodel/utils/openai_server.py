# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import asyncio
import hashlib
import ipaddress
import os
import secrets
import threading
import time
import uuid
import weakref
from collections import deque
from concurrent.futures import Future
from contextlib import asynccontextmanager

import torch

from gptqmodel_torch.kv_policy import BatchingConfig, KVCacheConfig

from .generation_result import GenerationResult
from .load_policy import DEFAULT_QUEUE_SIZE, ServeConfig, ServerReady, validate_serve_mode


try:
    import uvicorn
    from anyio import CapacityLimiter, to_thread
    from fastapi import FastAPI, Header, HTTPException, Request
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field
    from starlette.datastructures import Headers
    from starlette.middleware.trustedhost import TrustedHostMiddleware
except ModuleNotFoundError as exception:
    raise type(exception)(
        "GPT-QModel OpenAi serve required dependencies are not installed.",
        "Please install via `pip install gptqmodel[openai] --no-build-isolation`.",
    )

# Environment fallback so the token does not have to be passed on the command line.
API_KEY_ENV = "GPTQMODEL_OPENAI_API_KEY"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 80

# Request bounds. A single unauthenticated request used to be able to ask for
# an unbounded generation or an unbounded body.
MAX_COMPLETION_TOKENS = 4096
MAX_CHOICES = 16
MAX_MESSAGES = 256
MAX_REQUEST_BODY_BYTES = 1 * 1024 * 1024

# Only the inference API is authenticated. Liveness/root routes stay open so
# probes and browsers do not need the key.
GUARDED_PREFIX = ("/v1", "/v2", "/inference")


def _resolve_api_keys(api_key) -> list:
    """Resolve configured keys.

    Only ``None`` falls back to the environment. Any explicit value is
    authoritative, so ``api_key=[]`` means "no authentication" instead of
    silently re-enabling the environment key.
    """
    if api_key is None:
        env_key = os.environ.get(API_KEY_ENV)
        keys = [env_key] if env_key else []
    elif isinstance(api_key, str):
        keys = [api_key]
    else:
        keys = list(api_key)
    # Blank entries must not silently disable authentication.
    return [key for key in keys if key]


def _token_digests(tokens: list) -> list:
    # Digesting first gives the comparison a fixed-length operand, so it cannot
    # expose the configured key length.
    return [hashlib.sha256(token.encode("utf-8")).digest() for token in tokens]


def _bearer_token_matches(authorization: str, api_tokens: list) -> bool:
    if not authorization:
        return False
    scheme, _, param = authorization.partition(" ")
    if scheme.lower() != "bearer":
        return False
    param_digest = hashlib.sha256(param.encode("utf-8")).digest()
    matched = False
    for token_digest in api_tokens:
        # `|=` instead of `break` keeps the work constant regardless of which key matches.
        matched |= secrets.compare_digest(param_digest, token_digest)
    return matched


class AuthenticationMiddleware:
    """Pure ASGI bearer-token authentication.

    Skipped in two cases:
        1. The HTTP method is OPTIONS (CORS preflight).
        2. The request path does not start with one of ``GUARDED_PREFIX``.
    """

    def __init__(self, app, tokens: list) -> None:
        self.app = app
        self.api_tokens = _token_digests(tokens)

    def verify_token(self, headers: Headers) -> bool:
        return _bearer_token_matches(headers.get("Authorization"), self.api_tokens)

    def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or scope.get("method") == "OPTIONS":
            return self.app(scope, receive, send)
        root_path = scope.get("root_path", "")
        url_path = scope["path"].removeprefix(root_path)
        if url_path.startswith(GUARDED_PREFIX):
            headers = Headers(scope=scope)
            if not self.verify_token(headers):
                response = JSONResponse(
                    content={"error": "Unauthorized"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                return response(scope, receive, send)
        return self.app(scope, receive, send)


class BodySizeLimitMiddleware:
    """Reject an HTTP request whose body exceeds ``max_bytes``.

    The body is buffered only up to the limit, so a chunked request without a
    ``Content-Length`` header is bounded too. A declared oversize body is
    rejected before it is read.
    """

    def __init__(self, app, max_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        headers = Headers(scope=scope)
        declared = headers.get("content-length")
        if declared is not None:
            try:
                if int(declared) > self.max_bytes:
                    return await self._reject(scope, receive, send)
            except ValueError:
                # Invalid Content-Length; fall back to bounded streaming check below.
                # This preserves behavior and still enforces max body size safely.
                pass

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return None
            body.extend(message.get("body", b""))
            if len(body) > self.max_bytes:
                return await self._reject(scope, receive, send)
            if not message.get("more_body", False):
                break

        replayed = False

        async def replay_receive():
            nonlocal replayed
            if replayed:
                # The application consumed the request; wait for disconnect.
                return await receive()
            replayed = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        return await self.app(scope, replay_receive, send)

    @staticmethod
    async def _reject(scope, receive, send):
        response = JSONResponse(
            content={"detail": f"Request body exceeds the {MAX_REQUEST_BODY_BYTES} byte limit."},
            status_code=413,
        )
        return await response(scope, receive, send)


def _sequence_end(row, eos_token_id, pad_token_id):
    """Return ``(token_count, finish_reason)`` for one generated row.

    Counting runs to the first EOS, inclusive, and stops there. Masking every
    ``pad_token_id`` occurrence would also delete the EOS whenever a tokenizer
    reuses one id for both (Qwen and Mistral do), which both under-counts the
    sequence and turns a real ``stop`` into ``length``. Anything after the EOS
    is padding, including a second EOS written as the pad value.
    """
    ids = [int(token) for token in row.tolist()]
    if eos_token_id is not None:
        if isinstance(eos_token_id, int):
            eos_set = {eos_token_id}
        else:
            eos_set = {int(e) for e in eos_token_id if e is not None}
        for index, token in enumerate(ids):
            if token in eos_set:
                return index + 1, "stop"
    if pad_token_id is not None:
        # No EOS: a row that only ends in padding was cut short by the budget.
        while ids and ids[-1] == pad_token_id:
            ids.pop()
    return len(ids), "length"


def _resolve_eos_token_ids(model, tokenizer) -> list[int]:
    """Collect all valid EOS token IDs from the model config and tokenizer."""
    ids: list[int] = []
    gen_config = getattr(model, "generation_config", None)
    if gen_config is not None:
        cfg_eos = getattr(gen_config, "eos_token_id", None)
        if isinstance(cfg_eos, int):
            ids.append(cfg_eos)
        elif isinstance(cfg_eos, (list, tuple, set)):
            ids.extend(int(x) for x in cfg_eos if x is not None)

    model_config = getattr(model, "config", None)
    if model_config is not None:
        cfg_eos = getattr(model_config, "eos_token_id", None)
        if isinstance(cfg_eos, int):
            ids.append(cfg_eos)
        elif isinstance(cfg_eos, (list, tuple, set)):
            ids.extend(int(x) for x in cfg_eos if x is not None)

    if tokenizer is not None:
        tok_eos = getattr(tokenizer, "eos_token_id", None)
        if isinstance(tok_eos, int):
            ids.append(tok_eos)
        elif isinstance(tok_eos, (list, tuple, set)):
            ids.extend(int(x) for x in tok_eos if x is not None)

    return list(dict.fromkeys(ids))


def _flatten_content_parts(content) -> str:
    """Return the plain text of one OpenAI ``content`` field.

    The Chat Completions API accepts either a string or an array of content
    parts (``[{"type": "text", "text": "..."}]``). Chat templates consume plain
    text, so the parts are concatenated in order. Passing the array straight to
    ``apply_chat_template`` either raised ``can only concatenate str (not
    "list") to str`` on templates that interpolate ``message.content`` (Qwen2.5)
    or rendered the Python repr of the list into the prompt (Llama-3.x), which
    silently inflated the prompt and conditioned the model on text the caller
    never sent (#6378).

    A non-text part is rejected: this server is text-only, and dropping an
    image silently would answer a different question than the caller asked.
    """

    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, (list, tuple)):
        raise ValueError(
            "`messages[].content` must be a string or an array of content parts."
        )

    texts = []
    for part in content:
        if isinstance(part, str):
            texts.append(part)
            continue
        if not isinstance(part, dict):
            raise ValueError(
                "`messages[].content` parts must be objects with a `type` field."
            )
        part_type = part.get("type", "text")
        if part_type != "text":
            raise ValueError(
                f"Unsupported content part type `{part_type}`: this server accepts text parts only."
            )
        text = part.get("text")
        if not isinstance(text, str):
            raise ValueError("A `text` content part needs a string `text` field.")
        texts.append(text)
    return "".join(texts)


def _normalize_chat_messages(messages) -> list:
    """Flatten every message's ``content`` into the text a template expects."""

    normalized = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Each entry of `messages` must be an object.")
        content = _flatten_content_parts(message.get("content"))
        normalized.append({**message, "content": content})
    return normalized


def _capture_rng_state():
    """Capture the CPU RNG state plus the accelerator state when it exists.

    ``torch.cuda.is_initialized()`` is used instead of ``is_available()`` so a
    CPU-only request never creates a CUDA context just to read its state.
    """
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    return torch.get_rng_state(), cuda_states


def _restore_rng_state(state) -> None:
    cpu_state, cuda_states = state
    torch.set_rng_state(cpu_state)
    if cuda_states is not None:
        torch.cuda.set_rng_state_all(cuda_states)


def _coerce_generation_results(outputs) -> list:
    """Normalise whatever a runtime adapter returned into ``GenerationResult``s.

    A bare string is one result (iterating it would emit one choice per
    character). Mappings and objects are never iterated: only an explicit
    ``{"text": ...}`` mapping or a ``.texts`` sequence is understood, and
    anything else raises instead of silently producing `str()` of an object.
    """
    from collections.abc import Mapping as _Mapping

    if isinstance(outputs, GenerationResult):
        return [outputs]
    if isinstance(outputs, str):
        return [GenerationResult(outputs)]
    if isinstance(outputs, _Mapping):
        if isinstance(outputs.get("text"), str):
            return [
                GenerationResult(
                    outputs["text"],
                    completion_tokens=outputs.get("completion_tokens"),
                    finish_reason=outputs.get("finish_reason"),
                )
            ]
        raise TypeError(
            "Runtime adapter returned a mapping without a `text` string; "
            f"got keys {sorted(map(str, outputs))}."
        )
    texts = getattr(outputs, "texts", None)
    if isinstance(texts, (list, tuple)):
        outputs = texts
    if isinstance(outputs, (list, tuple)):
        results = []
        for item in outputs:
            if isinstance(item, GenerationResult):
                results.append(item)
            elif isinstance(item, str):
                results.append(GenerationResult(item))
            elif isinstance(item, _Mapping) and isinstance(item.get("text"), str):
                results.append(
                    GenerationResult(
                        item["text"],
                        completion_tokens=item.get("completion_tokens"),
                        finish_reason=item.get("finish_reason"),
                    )
                )
            else:
                raise TypeError(
                    "Runtime adapter result entries must be strings or describe a sequence; "
                    f"got {type(item).__name__}."
                )
        return results
    raise TypeError(
        "Runtime adapter results must be text, a sequence of text, or a value exposing "
        f"`texts`; got {type(outputs).__name__}."
    )


class _Admission:
    """Limit work before tokenization, with FIFO handoff across request event loops."""

    def __init__(self, capacity, queue_size):
        # A generation worker waits for the batcher future. Keep those waits
        # off Starlette's shared limiter so health and shutdown remain available.
        self.workers = CapacityLimiter(capacity)
        self._free = capacity
        self._queue_size = queue_size
        self._waiting = deque()
        self._lock = threading.Lock()
        self._closed = False

    @property
    def waiting(self):
        with self._lock:
            return len(self._waiting)

    @asynccontextmanager
    async def slot(self, connection):
        ticket = None
        with self._lock:
            if self._closed:
                raise HTTPException(status_code=503, detail="Server is shutting down.")
            if self._free:
                self._free -= 1
            elif len(self._waiting) < self._queue_size:
                ticket = Future()
                self._waiting.append(ticket)
            else:
                raise HTTPException(status_code=429, detail="Generation queue is full.",
                                    headers={"Retry-After": "1"})
        try:
            if ticket is not None:
                ready = asyncio.wrap_future(ticket)
                while not ready.done():
                    await asyncio.wait((ready,), timeout=0.25)
                    if await connection.is_disconnected():
                        raise HTTPException(status_code=499, detail="Client disconnected.")
                if not ready.result():
                    raise HTTPException(status_code=503, detail="Server is shutting down.")
            yield
        finally:
            with self._lock:
                if self._closed:
                    pass  # close() already drained the queue.
                elif ticket is not None and not ticket.done():
                    self._waiting.remove(ticket)
                elif self._waiting:
                    # Reserve the slot for the oldest waiter before a new arrival can take it.
                    self._waiting.popleft().set_result(True)
                else:
                    self._free += 1

    def close(self):
        with self._lock:
            self._closed = True
            while self._waiting:
                self._waiting.popleft().set_result(False)


class _EndpointState:
    """Small mutable holder shared with the FastAPI endpoint closures.

    FastAPI classifies every registered endpoint through process-wide
    ``lru_cache``s keyed by the endpoint callable itself, so the endpoint
    functions are never released while the process lives. Closing over
    ``OpenAiServer`` would therefore pin the served model and its weights for
    the rest of the process. The endpoints close over this holder instead;
    ``release()`` empties the heavy references on shutdown, leaving only this
    tiny object in FastAPI's caches.
    """

    __slots__ = (
        "model",
        "tokenizer",
        "src",
        "generation_lock",
        "admission",
        "batcher",
        "api_keys",
        "api_tokens",
        "server_ref",
    )

    def __init__(self, server, model, admission):
        self.admission = admission
        self.model = model
        self.tokenizer = model.tokenizer
        self.src = server.src
        # Protect model and seed state for non-batched generation.
        self.generation_lock = threading.Lock()
        self.batcher = None
        self.api_keys = server.api_keys
        self.api_tokens = server.api_tokens
        # A weak reference keeps the server reachable for the `/shutdown`
        # endpoint without making the cached endpoint pin the server.
        self.server_ref = weakref.ref(server)

    def release(self):
        self.admission.close()
        self.model = None
        self.tokenizer = None
        batcher, self.batcher = self.batcher, None
        if batcher is not None:
            batcher.close()

    def token_matches(self, authorization: str) -> bool:
        return _bearer_token_matches(authorization, self.api_tokens)


class _ServingUvicorn(uvicorn.Server):
    """Signal readiness after Uvicorn binds its sockets, beyond ASGI lifespan startup."""

    def __init__(self, config):
        super().__init__(config)
        self.listening = Future()

    async def startup(self, sockets=None):
        await super().startup(sockets=sockets)
        if self.started and not self.should_exit:
            self.listening.set_result(True)


class OpenAiServer:
    def __init__(self, model, api_key: str = None, allowed_hosts: list = None,
                 batching: BatchingConfig | None = None, kv: KVCacheConfig | None = None,
                 concurrency: int | None = None, queue_size: int = DEFAULT_QUEUE_SIZE):
        config = ServeConfig(batching=batching, kv=kv, concurrency=concurrency, queue_size=queue_size)
        batching = config.batching
        capacity = concurrency or (batching.max_batch_size if batching else 1)
        self.uvicorn_server = None
        self.app = FastAPI()
        self.model = model
        self.tokenizer = model.tokenizer
        # Some native configs omit the model name. Use the resolved checkpoint in that case.
        self.src = str(getattr(model.config, "name_or_path", None) or getattr(model, "model_local_path", None) or "")
        self.api_keys = _resolve_api_keys(api_key)
        self.api_tokens = _token_digests(self.api_keys)
        self.allowed_hosts_override = list(allowed_hosts) if allowed_hosts is not None else None
        self._host_validation_installed = False
        # Endpoints close over this holder rather than over `self`: FastAPI's
        # process-wide callable caches never release an endpoint, so a closure
        # over `self` would pin the model forever.
        self._endpoint_state = _EndpointState(self, model, _Admission(capacity, queue_size))
        self._generation_lock = self._endpoint_state.generation_lock
        self.app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_REQUEST_BODY_BYTES)
        if self.api_keys:
            self.app.add_middleware(AuthenticationMiddleware, tokens=self.api_keys)
        self.setup_routes()
        if batching is not None:
            self._endpoint_state.batcher = model.continuous_batcher(
                batching=batching, kv=kv,
            )

    def _token_matches(self, authorization: str) -> bool:
        return _bearer_token_matches(authorization, self.api_tokens)

    @staticmethod
    def _is_loopback(request: Request) -> bool:
        client = request.client
        if client is None or not client.host:
            return False
        try:
            return ipaddress.ip_address(client.host).is_loopback
        except ValueError:
            return False

    def setup_routes(self):
        state = self._endpoint_state

        class OpenAiRequest(BaseModel):
            model_config = {"extra": "forbid"}

            model: str = ""
            messages: list = Field(default_factory=list, max_length=MAX_MESSAGES)
            max_tokens: int | None = Field(default=None, ge=1, le=MAX_COMPLETION_TOKENS)
            max_completion_tokens: int | None = Field(default=None, ge=1, le=MAX_COMPLETION_TOKENS)
            temperature: float = Field(default=0.0, ge=0.0)
            top_p: float = 1.0
            n: int = Field(default=1, ge=1, le=MAX_CHOICES)
            stop: list | str | None = None
            stream: bool = False
            seed: int | None = None

        class OpenAiResponseMessage(BaseModel):
            role: str = "assistant"
            content: str

        class OpenAiResponseChoice(BaseModel):
            message: OpenAiResponseMessage
            index: int = 0
            finish_reason: str | None = None

        class OpenAiUsage(BaseModel):
            prompt_tokens: int = 0
            # `None` means "not reported by the backend". A fabricated 0 would
            # understate usage for every text-returning runtime adapter.
            completion_tokens: int | None = None
            total_tokens: int | None = None

        class OpenAiResponse(BaseModel):
            id: str = ""
            object: str = "chat.completion"
            created: int
            model: str
            choices: list[OpenAiResponseChoice]
            usage: OpenAiUsage | None = None

        def _stop_list(stop) -> list:
            if stop is None:
                return []
            if isinstance(stop, str):
                # An empty scalar must be ignored exactly like an empty list
                # entry: it matches at position zero and would drop the answer.
                return [stop] if stop else []
            return [value for value in stop if isinstance(value, str) and value]

        def _strip_stop(text: str, stop_strings: list):
            """Trim at the earliest stop sequence and report whether one was hit."""
            earliest = None
            for stop_string in stop_strings:
                index = text.find(stop_string)
                if index != -1 and (earliest is None or index < earliest):
                    earliest = index
            if earliest is None:
                return text, False
            return text[:earliest], True

        @self.app.post("/v1/chat/completions", response_model=OpenAiResponse)
        async def create_completion(request: OpenAiRequest, connection: Request):
            # Requests waiting for capacity should never occupy a worker or GPU memory.
            async with state.admission.slot(connection):
                return await to_thread.run_sync(generate_completion, request, limiter=state.admission.workers)

        def generate_completion(request: OpenAiRequest):
            if request.stream:
                raise HTTPException(status_code=400, detail="Streaming is not currently supported.")

            if not request.messages:
                raise HTTPException(status_code=400, detail="`messages` must not be empty.")

            # The SDK lets `content` be a string or an array of content parts;
            # templates only understand text, so flatten before templating.
            try:
                messages = _normalize_chat_messages(request.messages)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            # Keep strong locals for the whole request so a concurrent
            # `shutdown()` can drop the server's references without breaking a
            # generation that already started.
            batcher = state.batcher
            model = state.model
            tokenizer = state.tokenizer
            if model is None or tokenizer is None:
                raise HTTPException(status_code=503, detail="Server is shutting down.")

            max_tokens = (
                request.max_completion_tokens
                if request.max_completion_tokens is not None
                else (request.max_tokens if request.max_tokens is not None else 256)
            )

            try:
                model_inputs = tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    return_tensors='pt',
                )

                if isinstance(model_inputs, torch.Tensor):
                    model_inputs = model_inputs.to(model.device)
                    generate_inputs = {"inputs": model_inputs}
                    prompt_length = model_inputs.size(-1)
                else:
                    model_inputs = model_inputs.to(model.device)
                    input_ids = model_inputs["input_ids"]
                    generate_inputs = dict(model_inputs)
                    prompt_length = input_ids.size(-1)

                stop_strings = _stop_list(request.stop)
                do_sample = request.temperature != 0.0

                eos_ids = _resolve_eos_token_ids(model, tokenizer)
                eos_arg = eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None)

                generate_kwargs = {
                    "max_new_tokens": max_tokens,
                    "do_sample": do_sample,
                }
                if eos_arg is not None:
                    generate_kwargs["eos_token_id"] = eos_arg
                if request.seed is not None and getattr(model, "_runtime_generate", None) is not None:
                    generate_kwargs["seed"] = request.seed
                if do_sample:
                    generate_kwargs["temperature"] = request.temperature
                    generate_kwargs["top_p"] = request.top_p
                if request.n != 1:
                    if not do_sample:
                        # Greedy decoding produces a single sequence.
                        raise HTTPException(
                            status_code=400,
                            detail="`n` must be 1 when `temperature` is 0 (greedy decoding). "
                            "Set `temperature` > 0 to request multiple sequences.",
                        )
                    generate_kwargs["num_return_sequences"] = request.n

                if stop_strings:
                    if getattr(model, "_runtime_generate", None) is None:
                        # Native generation uses the tokenizer to match stop strings.
                        generate_kwargs["stop_strings"] = stop_strings
                        generate_kwargs["tokenizer"] = tokenizer
                    else:
                        # External runtime adapters accept the OpenAI-style `stop` argument.
                        generate_kwargs["stop"] = stop_strings

                # Native generation uses the global RNG, which
                # is seeded for this one call. Seeding outside the lock would let
                # a concurrent request overwrite the seed before the model reads
                # it, and leaving it applied would move every later caller onto
                # this request's random stream. Capture, seed, generate and
                # restore therefore all happen while the generation lock is held.
                seeded = request.seed is not None and getattr(model, "_runtime_generate", None) is None
                rng_state = None
                if batcher is not None:
                    if do_sample or request.n != 1 or stop_strings:
                        raise HTTPException(status_code=400, detail="Native continuous batching supports greedy "
                                            "single-choice requests with EOS or a token limit.")
                    ids = generate_inputs.get("input_ids", generate_inputs.get("inputs"))
                    if ids.ndim != 2 or ids.size(0) != 1 or set(generate_inputs) - {"input_ids", "inputs", "attention_mask"}:
                        raise HTTPException(status_code=400, detail="Expected one tokenized text prompt.")
                    prompt = ids[0]
                    mask = generate_inputs.get("attention_mask")
                    if mask is not None:
                        prompt = prompt[mask[0].bool()]
                    extra = {}
                    if getattr(getattr(batcher, "dispatcher", None), "requires_source", False) is True:
                        config = model.model.config
                        start = getattr(model.model.generation_config, "decoder_start_token_id", None)
                        if start is None:
                            start = getattr(config, "decoder_start_token_id", None)
                        if start is None:
                            raise HTTPException(status_code=400, detail="The decoder needs a start token.")
                        source = {"input_ids": ids}
                        if mask is not None:
                            source["attention_mask"] = mask
                        extra["processor_inputs"] = source
                        prompt = ids.new_tensor([start])
                    tokens = batcher.submit(
                        prompt.tolist(), max_new_tokens=max_tokens, eos_token_ids=eos_ids, **extra,
                    ).result()
                    outputs = torch.cat((ids, ids.new_tensor([tokens])), dim=1)
                else:
                    with state.generation_lock:
                        if seeded:
                            rng_state = _capture_rng_state()
                            torch.manual_seed(request.seed)
                        try:
                            with torch.inference_mode():
                                outputs = model.generate(**generate_kwargs, **generate_inputs)
                        finally:
                            # Restore before releasing the lock: otherwise the next
                            # request can seed and start generating, and this
                            # request's restore then overwrites its RNG state.
                            if rng_state is not None:
                                _restore_rng_state(rng_state)

                pad_token_id = tokenizer.pad_token_id
                eos_token_id = eos_ids or tokenizer.eos_token_id

                if torch.is_tensor(outputs):
                    generated_ids = outputs[:, prompt_length:]
                    generated_texts = tokenizer.batch_decode(
                        generated_ids,
                        skip_special_tokens=True,
                    )
                    # Count each sequence separately: usage aggregates them, while a
                    # single row length is only the max across the batch.
                    token_counts = []
                    finish_reasons = []
                    for row in generated_ids:
                        count, reason = _sequence_end(row, eos_token_id, pad_token_id)
                        token_counts.append(count)
                        finish_reasons.append(reason)
                else:
                    results = _coerce_generation_results(outputs)
                    generated_texts = [result.text for result in results]
                    # An adapter that reports its own counts keeps them; one that
                    # returns only text yields `None`, which is reported as unknown
                    # rather than as a fabricated zero.
                    token_counts = [result.completion_tokens for result in results]
                    finish_reasons = [result.finish_reason for result in results]

                # Unknown counts stay unknown instead of being summed as zero.
                known_counts = [count for count in token_counts if count is not None]
                completion_tokens = sum(known_counts) if known_counts else None

                trimmed = [_strip_stop(text, stop_strings) for text in generated_texts]
                generated_texts = [text for text, _ in trimmed]
                # A sequence cut by a stop string ends on that stop, not on the budget.
                finish_reasons = [
                    "stop" if matched else reason for reason, (_, matched) in zip(finish_reasons, trimmed)
                ]

                choices = [
                    OpenAiResponseChoice(
                        message=OpenAiResponseMessage(content=gen_text),
                        index=i,
                        finish_reason=finish_reasons[i],
                    )
                    for i, gen_text in enumerate(generated_texts)
                ]

                usage = OpenAiUsage(prompt_tokens=prompt_length)
                if completion_tokens is not None:
                    usage.completion_tokens = completion_tokens
                    usage.total_tokens = prompt_length + completion_tokens

                return OpenAiResponse(
                    id=f"{uuid.uuid4()}",
                    created=int(time.time()),
                    model=state.src,
                    choices=choices,
                    usage=usage,
                )
            except HTTPException:
                raise
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/")
        def read_root():
            return {"message": "GPT-QModel OpenAI Compatible Server is running."}

        @self.app.get("/health")
        async def health():
            # Unauthenticated liveness probe; deliberately outside GUARDED_PREFIX.
            return {"status": "ok"}

        @self.app.get("/shutdown")
        def shutdown(request: Request, authorization: str | None = Header(default=None)):
            # Stopping the service is privileged. When a key is configured it is
            # the only accepted credential: a loopback peer is not authorization,
            # because any page open on the host can issue a cross-site GET here.
            # Loopback is only sufficient while the server has no key at all.
            if state.api_keys:
                allowed = state.token_matches(authorization)
                detail = "`/shutdown` requires a valid API key."
            else:
                allowed = OpenAiServer._is_loopback(request)
                detail = "`/shutdown` requires a loopback caller when no API key is configured."
            if not allowed:
                raise HTTPException(status_code=403, detail=detail)
            server = state.server_ref()
            if server is not None:
                server.shutdown()
            return {"message": "Server is shutting down..."}

    @staticmethod
    def _is_loopback_host(host: str) -> bool:
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            # A hostname such as "localhost" is loopback; anything else is exposed.
            return host in {"localhost", "localhost.localdomain"}

    @classmethod
    def _validate_bind(cls, host: str, api_keys: list) -> None:
        """Refuse an unauthenticated listener that is reachable from the network.

        Binding to a non-loopback address is an explicit deployment decision,
        but without a key it exposes inference and `/shutdown` to every peer
        that can reach the port. Opt in by passing `api_key=`.
        """

        if api_keys or cls._is_loopback_host(host):
            return
        raise ValueError(
            f"Refusing to bind the GPT-QModel OpenAI server to non-loopback host {host!r} "
            "without an API key. Pass `api_key=` (or set GPTQMODEL_OPENAI_API_KEY), or bind "
            "to 127.0.0.1 and use an SSH tunnel."
        )

    def _allowed_hosts_for(self, host: str) -> list:
        if self.allowed_hosts_override is not None:
            return list(self.allowed_hosts_override)
        if self._is_loopback_host(host):
            # DNS rebinding presents the attacker's Host name to a loopback
            # listener; only accept the loopback spellings.
            return ["localhost", "127.0.0.1", "::1", "[::1]"]
        # An explicit non-loopback bind already opted into network exposure and
        # authenticated the API; accept any Host unless the caller narrows it.
        return ["*"]

    def _install_host_validation(self, host: str) -> None:
        if self._host_validation_installed:
            return
        self.app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=self._allowed_hosts_for(host),
        )
        self._host_validation_installed = True

    def start(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, mode: str = "async") -> ServerReady:
        validate_serve_mode(mode)
        self._validate_bind(host, self.api_keys)
        self._install_host_validation(host)
        config = uvicorn.Config(self.app, host=host, port=port, log_level="info")
        server = self.uvicorn_server = _ServingUvicorn(config)
        ready = ServerReady(server.listening)

        def run_server():
            try:
                server.run()
            except (Exception, SystemExit) as exc:
                if server.listening.done():
                    raise
                # Uvicorn converts bind errors to SystemExit. Send a normal
                # exception across the thread boundary without retaining its frames.
                cause = exc.__context__ if isinstance(exc, SystemExit) else exc
                server.listening.set_exception(RuntimeError(f"Server startup failed: {cause or exc}"))
            finally:
                if not server.listening.done():
                    server.listening.set_exception(RuntimeError("Server stopped before it was ready."))
                self._release()

        if mode == "async":
            threading.Thread(target=run_server, name="gptqmodel-serve", daemon=False).start()
        else:
            run_server()
            ready.result()
        return ready

    def shutdown(self):
        if self.uvicorn_server is not None:
            self.uvicorn_server.should_exit = True
            print("GPT-QModel OpenAi Server is shutting down...")
        self._release()

    def _release(self):
        """Drop the references that keep a served model resident.

        Idempotent: called from both ``shutdown()`` and the ``/shutdown``
        endpoint. The FastAPI caches still hold the endpoint closures, but
        those close over ``_EndpointState``, which no longer owns the model or
        tokenizer after this call.
        """
        state = self._endpoint_state
        if state is not None:
            state.release()
            self._endpoint_state = None
        self.model = None
        self.tokenizer = None
        self.app = None
