# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Lifecycle regression tests for the OpenAI-compatible server.

FastAPI classifies registered endpoints through process-wide ``lru_cache``s
keyed by the endpoint callable itself. The endpoints used to close over
``OpenAiServer``, so the caches pinned the served model and its weights for the
rest of the process. These tests use a CPU stub model because the defect is a
Python reference chain, not a GPU behaviour.
"""

import asyncio
import gc
import json
import os
import socket
import time
import urllib.request
import weakref

import pytest
import torch


pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from fastapi.dependencies import models as fastapi_dependency_models

from gptqmodel import ServerConfig
from gptqmodel.models.base import BaseQModel
from gptqmodel.utils.openai_server import OpenAiServer
from tests.accelerator_gates import requires_nvidia_cuda


pytestmark = [pytest.mark.cpu]


class _StubConfig:
    name_or_path = "stub-model"


class _StubTokenizer:
    pad_token_id = 0
    eos_token_id = 0


class _ServeStub:
    """Minimal stand-in for ``GPTQModel`` that exercises ``BaseQModel.serve*``."""

    serve = BaseQModel.serve
    serve_shutdown = BaseQModel.serve_shutdown

    def __init__(self):
        self.tokenizer = _StubTokenizer()
        self.config = _StubConfig()
        self.device = "cpu"
        self._runtime_generate = None
        self.server = None


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _start(model):
    port = _free_port()
    ready = model.serve(ServerConfig(host="127.0.0.1", port=port))
    assert ready.result(timeout=15) is True
    return model.server, port


def _wait_until(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        gc.collect()
        if predicate():
            return True
        time.sleep(0.05)
    gc.collect()
    return predicate()


def _closure_values(call):
    for cell in getattr(call, "__closure__", None) or ():
        try:
            yield cell.cell_contents
        except ValueError:
            continue


def _references(start, target, max_depth: int = 3) -> bool:
    """Return whether ``target`` is reachable from ``start`` via strong refs."""

    if start is target:
        return True
    seen = {id(start)}
    frontier = [start]
    for _ in range(max_depth):
        next_frontier = []
        for obj in frontier:
            for ref in gc.get_referents(obj):
                if ref is target:
                    return True
                if id(ref) in seen:
                    continue
                seen.add(id(ref))
                next_frontier.append(ref)
        frontier = next_frontier
    return False


def _cached_call_identities_pinning(target):
    """Find FastAPI cache entries whose endpoint closure strongly pins ``target``."""

    call_identity_type = getattr(fastapi_dependency_models, "_CallIdentity", None)
    if call_identity_type is None:
        pytest.skip("FastAPI does not expose its callable-classification cache key")

    pinned = []
    for obj in gc.get_objects():
        if type(obj) is not call_identity_type:
            continue
        for value in _closure_values(obj.call):
            # The endpoints must close over a small holder, not over the server
            # (or anything else that still owns the served model).
            if isinstance(value, OpenAiServer) or type(value).__name__ == "_EndpointState":
                if _references(value, target):
                    pinned.append(getattr(obj.call, "__qualname__", repr(obj.call)))
                    break
    return pinned


def test_served_model_is_released_after_serve_shutdown():
    model = _ServeStub()
    model_ref = weakref.ref(model)
    server, _ = _start(model)
    try:
        model.serve_shutdown()
        owner_server = model.server

        # Keep the server itself alive: dropping the model must not depend on
        # the caller also dropping the server.
        del model
        assert _wait_until(lambda: model_ref() is None), (
            "the served model is still reachable after serve_shutdown(); FastAPI's "
            "process-wide callable caches are pinning an endpoint closure"
        )

        assert owner_server is None
        assert server.model is None
        assert server.tokenizer is None
        assert server.app is None
    finally:
        del server


def test_fastapi_callable_cache_does_not_pin_served_model():
    model = _ServeStub()
    server, _ = _start(model)
    try:
        model.serve_shutdown()

        pinned = _cached_call_identities_pinning(model)
        assert pinned == [], (
            "FastAPI's callable-classification cache pins endpoint closures that "
            f"still reference the served model: {pinned}"
        )
        assert not any(isinstance(referrer, OpenAiServer) for referrer in gc.get_referrers(model))
    finally:
        del server
        del model


def test_openai_server_shutdown_releases_references_without_start():
    model = _ServeStub()
    model_ref = weakref.ref(model)
    server = OpenAiServer(model=model)

    server.shutdown()
    server.shutdown()

    assert server.model is None
    assert server.tokenizer is None
    assert server.app is None

    del server
    del model
    gc.collect()
    assert model_ref() is None


def test_serve_shutdown_without_serve_is_idempotent():
    model = _ServeStub()

    model.serve_shutdown()
    model.serve_shutdown()

    assert model.server is None


def test_serve_can_restart_after_shutdown():
    model = _ServeStub()
    try:
        for _ in range(2):
            server, port = _start(model)
            assert server is not None
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as response:
                assert json.loads(response.read()) == {"status": "ok"}
            model.serve_shutdown()
            assert model.server is None
    finally:
        model.serve_shutdown()
        del model


def test_shutdown_endpoint_releases_served_model():
    model = _ServeStub()
    model_ref = weakref.ref(model)
    server, port = _start(model)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/shutdown", timeout=10) as response:
            assert json.loads(response.read())["message"] == "Server is shutting down..."

        assert server.model is None
        assert server.tokenizer is None
        assert server.app is None

        del model
        assert _wait_until(lambda: model_ref() is None)
    finally:
        del server


_GPU_MODEL_PATH = "/monster/data/model/Qwen2.5-0.5B-Instruct-gptq-4bit"


@pytest.mark.skipif(
    not requires_nvidia_cuda() or torch.cuda.get_device_capability(0) < (8, 0),
    reason="the VRAM check needs a Marlin-capable NVIDIA CUDA device",
)
@pytest.mark.skipif(not os.path.isdir(_GPU_MODEL_PATH), reason="local GPU checkpoint is unavailable")
def test_gpu_memory_does_not_grow_across_serve_cycles():
    from gptqmodel import BACKEND, GPTQModel, PlacementConfig

    allocations = []
    for _ in range(2):
        model = GPTQModel.load(_GPU_MODEL_PATH, backend=BACKEND.MARLIN, placement=PlacementConfig(device="cuda:0"))
        port = _free_port()
        ready = model.serve(ServerConfig(host="127.0.0.1", port=port, mode="async"))
        assert ready.result(timeout=60) is True
        model.serve_shutdown()
        assert model.server is None
        del model
        gc.collect()
        torch.cuda.empty_cache()
        allocations.append(torch.cuda.memory_allocated())

    growth_mib = (allocations[1] - allocations[0]) / 2**20
    assert growth_mib < 64, f"VRAM grew by {growth_mib:.1f} MiB across serve cycles: {allocations}"


def test_ready_waits_for_listener_and_survives_one_waiter_timing_out(monkeypatch):
    import threading

    import uvicorn

    release = threading.Event()
    startup = uvicorn.Server.startup

    async def delayed(server, *args, **kwargs):
        assert await asyncio.to_thread(release.wait, 10)
        await startup(server, *args, **kwargs)

    monkeypatch.setattr(uvicorn.Server, "startup", delayed)
    model = _ServeStub()
    port = _free_port()
    ready = model.serve(ServerConfig(port=port))

    async def check():
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(ready, timeout=0.05)
        release.set()
        assert await asyncio.wait_for(ready, timeout=10) is True
        assert await ready is True

    try:
        asyncio.run(check())
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
            assert response.status == 200
    finally:
        release.set()
        model.serve_shutdown()


def test_ready_reports_bind_failure():
    model = _ServeStub()
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        ready = model.serve(ServerConfig(port=occupied.getsockname()[1]))
        try:
            with pytest.raises(RuntimeError, match="startup failed"):
                asyncio.run(asyncio.wait_for(ready, timeout=10))
        finally:
            model.serve_shutdown()
