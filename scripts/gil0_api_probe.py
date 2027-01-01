#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Probe PyTorch APIs for free-threaded (``PYTHON_GIL=0``) safety.

A wheel built for CPython ``3.14t`` is not automatically thread-safe.  Some
PyTorch entry points take a global lock, some are unsafe to call from several
threads, and at least one (``torch._C._broadcast_coalesced``) has been observed
both to hang and to publish torn copies on a GIL-disabled build.

Each probe runs in its own subprocess with a hard timeout, so a hang is recorded
as a result instead of wedging the run.  Results feed
``pytorch_gil_0_compat.md``.

Usage::

    PYTHON_GIL=0 python scripts/gil0_api_probe.py --all --json /tmp/gil0.json
    PYTHON_GIL=0 python scripts/gil0_api_probe.py --only torch.cuda.mem_get_info

Run it with ``PYTHON_GIL=0`` on a free-threaded build; on a regular GIL build
the interpreter serializes the calls and every probe trivially passes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List

from gptqmodel import OffloadConfig


PROBE_TIMEOUT_SECONDS = 90
THREADS = 8
ITERS = 4
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Probes that must only run once, on the main thread (process-global state).
SINGLE_SHOT = {
    "CUDA/HIP Cholesky inverse out",
    "torch.cuda.CUDAGraph + torch.cuda.graph",
    # Creates a shared input and coordinates its lifetime across workers.
    "Tensor.record_stream",
    # Mutates libtorch's process-global num_threads and then checks a fresh
    # caller thread; concurrent probe invocations would observe each other's
    # scopes rather than this invocation's post-task state.
    "torch.set_num_threads (per worker)",
}


def _gpu_count() -> int:
    import torch

    try:
        return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
    except Exception:
        return 0


def _cholesky_inverse_devices(torch: Any) -> list:
    from gptqmodel_torch.linalg._gpu_bridge import supported_device

    devices = [torch.device("cuda", index) for index in range(_gpu_count())]
    return [device for device in devices if supported_device(torch.empty(0, device=device), kernel="cholesky_inverse")]


def build_probes() -> Dict[str, Callable[[], Any]]:
    import torch
    from torch.cuda import comm

    def t(size: int = 256) -> "torch.Tensor":
        return torch.randn(size, size, device="cuda")

    def cross_device_to() -> bool:
        source = torch.randn(2048, 2048, device="cuda:0")
        moved = source.to("cuda:1", non_blocking=True)
        torch.cuda.current_stream("cuda:1").synchronize()
        return torch.equal(moved.cpu(), source.cpu())

    def cross_device_copy() -> bool:
        source = torch.randn(2048, 2048, device="cuda:0")
        target = torch.empty_like(source, device="cuda:1")
        target.copy_(source, non_blocking=True)
        torch.cuda.current_stream("cuda:1").synchronize()
        return torch.equal(target.cpu(), source.cpu())

    def broadcast_coalesced() -> bool:
        first = torch.randn(8192, device="cuda:0")
        second = torch.randn(8192, device="cuda:0")
        replicas = comm.broadcast_coalesced([first, second], [0, 1])[1]
        return torch.equal(replicas[0].cpu(), first.cpu()) and torch.equal(replicas[1].cpu(), second.cpu())

    def comm_broadcast() -> bool:
        source = torch.randn(8192, device="cuda:0")
        replica = comm.broadcast(source, [0, 1])[1]
        return torch.equal(replica.cpu(), source.cpu())

    def comm_reduce_add() -> bool:
        total = comm.reduce_add(
            [torch.ones(8192, device="cuda:0"), torch.ones(8192, device="cuda:1")],
            destination=0,
        )
        return bool(total.sum().item() == 16384)

    def comm_gather() -> bool:
        parts = comm.gather(
            [torch.ones(8192, device="cuda:0"), torch.ones(8192, device="cuda:1")],
            destination=0,
        )
        return bool(sum(part.sum().item() for part in parts) == 16384)

    def comm_scatter() -> bool:
        parts = comm.scatter(torch.ones(8192, device="cuda:0"), [0, 1])
        return all(bool(part.sum().item() == 8192) for part in parts)

    def cptc_private_pack_storage() -> None:
        regular = torch.arange(4096, dtype=torch.uint8)
        shared = regular.clone().share_memory_()
        assert not regular.is_shared() and shared.is_shared()
        copied = shared.to("cpu", copy=shared.is_shared()).contiguous()
        assert not copied.is_shared() and torch.equal(copied, regular)

    def strided_visibility_rows() -> None:
        tag = threading.get_native_id()
        for ordinal in range(2):
            with torch.cuda.device(ordinal):
                mask = (torch.arange(2 * 13 * 17, device="cuda") + tag) % 3 != 0
                rows = mask.reshape(2, 13, 17).transpose(0, 1).cpu().numpy()
                for query, row in enumerate(rows):
                    expected = bytes(
                        (head * 13 * 17 + query * 17 + col + tag) % 3 != 0
                        for head in range(2)
                        for col in range(17)
                    )
                    assert row.tobytes() == expected

    def event_roundtrip() -> bool:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            tensor = torch.ones(1024, device="cuda")
            event = torch.cuda.Event()
            event.record(stream)
        event.synchronize()
        return bool(tensor.sum().item() == 1024)

    def record_stream_shared_tensor() -> bool:
        assert not sys._is_gil_enabled()
        devices = [torch.device("cuda", index) for index in range(2)]
        for _ in range(ITERS):
            sources = [torch.full((1 << 18,), index + 1, device=device) for index, device in enumerate(devices)]
            ready = [torch.cuda.Event() for _ in devices]
            for event, device in zip(ready, devices):
                event.record(torch.cuda.current_stream(device))
            barrier = threading.Barrier(THREADS, timeout=30)

            def read(worker: int):
                index = worker % len(devices)
                device = devices[index]
                torch.cuda.set_device(device)
                stream = torch.cuda.Stream(device=device)
                with torch.cuda.stream(stream):
                    stream.wait_event(ready[index])
                    barrier.wait()
                    sources[index].record_stream(stream)
                    result = sources[index] + worker
                return stream, result

            with ThreadPoolExecutor(max_workers=THREADS) as workers:
                outputs = list(workers.map(read, range(THREADS)))
            sources.clear()
            # Pressure the producer's allocator before draining the readers.
            replacements = [torch.full((1 << 18,), -1, device=device) for device in devices for _ in range(8)]
            for worker, (stream, result) in enumerate(outputs):
                stream.synchronize()
                assert bool((result == worker + 1 + worker % len(devices)).all())
            del replacements
        return True

    def rng_roundtrip() -> bool:
        torch.cuda.set_rng_state_all(torch.cuda.get_rng_state_all())
        return True

    def graph_capture() -> bool:
        static_in = torch.randn(64, device="cuda")
        static_out = torch.empty_like(static_in)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out.copy_(static_in * 2)
        graph.replay()
        torch.cuda.synchronize()
        return torch.equal(static_out.cpu(), (static_in * 2).cpu())

    def save_load() -> bool:
        tensor = torch.randn(1024)
        handle = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
        path = handle.name
        handle.close()
        try:
            torch.save({"t": tensor}, path)
            return torch.equal(torch.load(path, weights_only=True)["t"], tensor)
        finally:
            os.unlink(path)

    class _CudaArrayExporter:
        def __init__(self, owner: torch.Tensor) -> None:
            self.owner = owner
            self.__cuda_array_interface__ = {
                "shape": tuple(owner.shape),
                "typestr": "|u1",
                "data": (owner.data_ptr(), False),
                "strides": None,
                "version": 3,
            }

    def cuda_array_interface_view() -> bool:
        """``GGUFCudaKernel`` exposes its ggml weight buffer this way (#4387)."""
        owner = torch.randint(0, 256, (257, 144), dtype=torch.uint8, device="cuda")
        exporter = _CudaArrayExporter(owner)
        with torch.inference_mode(False):
            view = torch.as_tensor(exporter, device=owner.device)
        del exporter
        same = view.data_ptr() == owner.data_ptr() and not view.is_inference()
        torch.cuda.current_stream().synchronize()
        return same and torch.equal(view.cpu(), owner.cpu())

    def generator_roundtrip() -> bool:
        generator = torch.Generator(device="cuda")
        generator.manual_seed(1234)
        return bool(torch.randn(64, generator=generator, device="cuda").abs().sum().item() > 0)

    def set_num_threads_thread_local() -> bool:
        """Split the intra-op budget across workers without leaking it globally.

        ``DeviceThreadPool`` installs ``torch.set_num_threads`` once per worker
        thread so each OpenMP team is bounded (issue #4356) while the
        process-global budget is restored immediately (issue #4796). The probe
        checks the new value inside the worker, that a nested thread created by
        the worker sees the ambient budget instead of the worker budget, and
        that a fresh thread created by the caller still sees the original
        budget.
        """

        from gptqmodel.utils.threadx import install_worker_intraop_threads, split_intraop_threads

        caller_before = torch.get_num_threads()
        target = split_intraop_threads(8, 8)
        if target != 1:
            raise AssertionError(f"split_intraop_threads(8, 8) returned {target}")
        if split_intraop_threads(4, 8) != 2:
            raise AssertionError("split_intraop_threads(4, 8) did not return 2")

        state: Dict[str, int] = {}

        def worker() -> None:
            install_worker_intraop_threads(target)
            state["worker"] = torch.get_num_threads()
            matrix = torch.randn(256, 256)
            state["sum_finite"] = int(torch.isfinite(matrix @ matrix).all())

            child: Dict[str, int] = {}

            def nested() -> None:
                child["value"] = torch.get_num_threads()
                child["sum_finite"] = int(torch.isfinite(matrix @ matrix).all())

            thread = threading.Thread(target=nested)
            thread.start()
            thread.join()
            state["child"] = child["value"]
            state["child_finite"] = child["sum_finite"]

        with ThreadPoolExecutor(max_workers=THREADS) as pool:
            list(pool.map(lambda _: worker(), range(THREADS)))

        if state["worker"] != target:
            raise AssertionError(f"worker saw {state['worker']}, expected {target}")
        if state["child"] != caller_before:
            raise AssertionError(
                f"nested thread inherited {state['child']}, expected the ambient {caller_before}"
            )
        if not (state["sum_finite"] and state["child_finite"]):
            raise AssertionError("matmul produced non-finite values under a split intra-op pool")
        fresh: Dict[str, int] = {}

        def fresh_thread() -> None:
            fresh["value"] = torch.get_num_threads()

        thread = threading.Thread(target=fresh_thread)
        thread.start()
        thread.join()
        if fresh["value"] != caller_before:
            raise AssertionError(
                f"worker set_num_threads leaked into a new caller thread: "
                f"{caller_before} -> {fresh['value']}"
            )
        if torch.get_num_threads() != caller_before:
            raise AssertionError(
                f"worker set_num_threads leaked into the caller: {caller_before} -> {torch.get_num_threads()}"
            )
        return True

    def cpu_autocast_override() -> bool:
        x = torch.full((1, 32), 1000.0)
        weight = torch.full((32, 1), 3.125)
        before = torch.is_autocast_enabled("cpu")
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outer = torch.is_autocast_enabled("cpu")
            narrowed = torch.mm(x, weight)
            with torch.autocast("cpu", enabled=False):
                inner = torch.is_autocast_enabled("cpu")
                wide = torch.mm(x, weight)
            resumed_enabled = torch.is_autocast_enabled("cpu")
            resumed = torch.mm(x, weight)
        correct = (
            not before
            and outer
            and not inner
            and resumed_enabled
            and not torch.is_autocast_enabled("cpu")
            and narrowed.dtype == resumed.dtype == torch.bfloat16
            and wide.dtype == torch.float32
            and narrowed.item() == resumed.item() == 99840.0
            and wide.item() == 100000.0
        )
        if not correct:
            raise AssertionError("CPU autocast state or FP32 reduction changed across a nested context")
        return True

    def cuda_autocast_disable() -> bool:
        x = torch.full((1, 32), 1000.0, device="cuda")
        weight = torch.full((32, 1), 3.125, device="cuda")
        before_dtype = torch.get_autocast_dtype("cuda")
        # BF16 keeps 100000 finite; FP16 would overflow it to `inf` and hide
        # the FP32 reduction this probe compares against.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outer = torch.is_autocast_enabled("cuda")
            outer_dtype = torch.get_autocast_dtype("cuda")
            narrowed = torch.mm(x, weight)
            with torch.autocast(device_type="cuda", enabled=False):
                inner = torch.is_autocast_enabled("cuda")
                # A disabled context keeps the enclosing dtype; only the
                # enabled flag changes.
                inner_dtype = torch.get_autocast_dtype("cuda")
                wide = torch.mm(x, weight)
            resumed_enabled = torch.is_autocast_enabled("cuda")
            resumed_dtype = torch.get_autocast_dtype("cuda")
            resumed = torch.mm(x, weight)
        correct = (
            outer
            and not inner
            and resumed_enabled
            and not torch.is_autocast_enabled("cuda")
            and before_dtype == torch.float16
            and outer_dtype == resumed_dtype == inner_dtype == torch.bfloat16
            and torch.get_autocast_dtype("cuda") is before_dtype
            and narrowed.dtype == resumed.dtype == torch.bfloat16
            and wide.dtype == torch.float32
            and narrowed.item() == resumed.item() == 99840.0
            and wide.item() == 100000.0
        )
        if not correct:
            raise AssertionError(
                "CUDA autocast state, context dtype, or FP32 reduction changed across a nested context"
            )
        return True

    def cuda_autocast_dtype() -> bool:
        # `torch.get_autocast_dtype` is read on the NF12 fallback path to
        # decide whether an active context narrows BF16 weights. The disabled
        # context keeps the enclosing dtype; only the enabled flag changes.
        before_enabled = torch.is_autocast_enabled("cuda")
        before_dtype = torch.get_autocast_dtype("cuda")
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outer_dtype = torch.get_autocast_dtype("cuda")
            with torch.autocast(device_type="cuda", enabled=False):
                disabled_enabled = torch.is_autocast_enabled("cuda")
                disabled_dtype = torch.get_autocast_dtype("cuda")
            resumed_dtype = torch.get_autocast_dtype("cuda")
        correct = (
            not before_enabled
            and before_dtype == torch.float16
            and outer_dtype == disabled_dtype == resumed_dtype == torch.bfloat16
            and not disabled_enabled
            and torch.get_autocast_dtype("cuda") is before_dtype
        )
        if not correct:
            raise AssertionError("torch.get_autocast_dtype is not thread-local across nested contexts")
        return True

    p2p_guard_verdict = {}

    def p2p_allocator_guard() -> bool:
        """Check CUDA/ROCm allocator guards from concurrent workers.

        Every cross-device copy consults this metadata-only guard, so it must be
        safe on worker threads and must return a stable verdict. The probe never
        issues a raw peer copy -- that is exactly the call the guard suppresses.
        """
        from gptqmodel.utils import p2p

        with p2p_guard_verdict_lock:
            if "value" not in p2p_guard_verdict:
                p2p_guard_verdict["value"] = (
                    p2p._raw_peer_copy_unsafe(),
                    p2p._rocm_peer_link_unusable(),
                    p2p._pytorch_owns_peer_enablement(),
                    p2p._rocm_nested_peer_disabled(),
                )
            expected = p2p_guard_verdict["value"]
        actual = (
            p2p._raw_peer_copy_unsafe(),
            p2p._rocm_peer_link_unusable(),
            p2p._pytorch_owns_peer_enablement(),
            p2p._rocm_nested_peer_disabled(),
        )
        if actual != expected:
            raise AssertionError("the P2P allocator guard verdict changed across threads")
        return True

    def set_device_isolation(index: int = 0) -> bool:
        device = index % max(_gpu_count(), 1)
        torch.cuda.set_device(device)
        return int(torch.cuda.current_device()) == device

    p2p_guard_verdict_lock = threading.Lock()
    nf12_lock = threading.Lock()
    nf12_thread = threading.local()
    nf12_next_device = [0]
    nf12_ready = [False]

    def nf12_ops() -> bool:
        import gptqmodel_nfx.nf12 as nf12

        # Build/compile on the main initializer path, then make the 8 workers
        # exercise actual concurrent operators on two visible GPUs.
        with nf12_lock:
            if not nf12_ready[0]:
                nf12.load()
                for device in range(2):
                    with torch.cuda.device(device):
                        w = torch.full((128, 512), 0.015625, dtype=torch.bfloat16, device="cuda")
                        p = nf12.encode(w)
                        decoded = nf12.decode_fp32(p)
                        nf12.sub_fp32(p, torch.zeros_like(decoded))
                        x = torch.full((1, 512), 0.125, dtype=torch.float32, device="cuda")
                        nf12.linear_fp32(x, p)
                        nf12.linear(x.bfloat16(), p)
                        nf12.embedding(torch.tensor([0, 127], device="cuda"), p)
                        row_p, row_e, _, _ = nf12.rowmajor_pack(p)
                        nf12.rowmajor_embedding(
                            torch.tensor([0, 127], device="cuda"), row_p, row_e, p.exp_base
                        )
                        short = nf12.encode(torch.full(
                            (1024, 256), 0.015625, dtype=torch.bfloat16, device="cuda"))
                        nf12.linear_bf16_fp32(x[:, :256].bfloat16(), short)
                nf12_ready[0] = True
            if not hasattr(nf12_thread, "device"):
                nf12_thread.device = nf12_next_device[0] % 2
                nf12_next_device[0] += 1
        torch.cuda.set_device(nf12_thread.device)
        w = torch.full((128, 512), 0.015625, dtype=torch.bfloat16, device="cuda")
        p = nf12.encode(w)
        x = torch.full((1, 512), 0.125, dtype=torch.float32, device="cuda")
        ids = torch.tensor([0, 127], device="cuda")
        restored = nf12.decode(p)
        restored_fp32 = nf12.decode_fp32(p)
        wq_zero = torch.zeros_like(restored_fp32)
        restored_sub = nf12.sub_fp32(p, wq_zero)
        y_bf16 = nf12.linear(x.bfloat16(), p)
        y_fp32 = nf12.linear_fp32(x, p)
        gathered = nf12.embedding(ids, p)
        row_p, row_e, _, _ = nf12.rowmajor_pack(p)
        row_gathered = nf12.rowmajor_embedding(ids, row_p, row_e, p.exp_base)
        row_gathered_one = nf12.rowmajor_embedding(
            ids[:1], row_p, row_e, p.exp_base
        )
        short = nf12.encode(torch.full(
            (1024, 256), 0.015625, dtype=torch.bfloat16, device="cuda"))
        y_mma_fp32 = nf12.linear_bf16_fp32(x[:, :256].bfloat16(), short)
        torch.cuda.current_stream().synchronize()
        if not (torch.equal(restored, w)
                and torch.equal(restored_fp32.view(torch.int32), restored.float().view(torch.int32))
                and torch.equal(restored_sub.view(torch.int32), restored_fp32.view(torch.int32))
                and bool(torch.all(y_bf16 == 1))
                and bool(torch.all(y_fp32 == 1))
                and bool(torch.all(y_mma_fp32 == 0.5))
                and bool(torch.all(gathered == 0.015625))
                and bool(torch.equal(row_gathered, gathered))
                and bool(torch.equal(row_gathered_one, gathered[:1]))):
            raise AssertionError(
                "concurrent NF12 encode/decode/linear/embedding/rowmajor returned wrong values"
            )
        return True

    nf12_hip_embedding_lock = threading.Lock()
    nf12_hip_embedding_thread = threading.local()
    nf12_hip_embedding_next_device = [0]
    nf12_hip_embedding_state = {}

    def nf12_hip_embedding() -> bool:
        """Exercise packed row lookup and linear concurrently on two ROCm GPUs."""
        from gptqmodel.utils import nf12_codec, nf12_hip

        with nf12_hip_embedding_lock:
            if not nf12_hip_embedding_state:
                weight = torch.arange(128 * 512, dtype=torch.float32).reshape(128, 512)
                weight = (weight * 0.00001).bfloat16()
                weight[7, 0] = -0.0
                packed, escapes, base = nf12_codec.encode(weight)
                ids_cpu = torch.tensor([0, 7, 63, 127, -1, 128], dtype=torch.int64)
                golden = torch.zeros((ids_cpu.numel(), 512), dtype=torch.bfloat16)
                golden[:4] = weight[ids_cpu[:4]]
                linear_x = torch.zeros((16, 512), dtype=torch.bfloat16)
                linear_x[:, 0] = 1
                linear_golden = weight[:, 0].expand(16, weight.shape[0]).contiguous()
                linear_golden[:, 7] = 0.0
                for device in range(2):
                    with torch.cuda.device(device):
                        if not nf12_hip.prewarm_nf12_hip_extension():
                            raise RuntimeError(f"NF12 HIP extension unavailable: {nf12_hip.last_error()}")
                        p = packed.to("cuda")
                        e = escapes.to("cuda")
                        row_p, row_e, _, _ = nf12_hip.rowmajor_pack(p, e, base)
                        ids = ids_cpu.to("cuda")
                        nf12_hip.embedding(ids, p, e, base)
                        nf12_hip.rowmajor_embedding(ids, row_p, row_e, base)
                        decode_golden = nf12_hip.decode(p, e, base)
                        decode_golden_fp32 = nf12_hip.decode_fp32(p, e, base)
                        nf12_hip.sub_fp32(
                            p, e, base, torch.zeros_like(decode_golden_fp32)
                        )
                        x = linear_x.to("cuda")
                        nf12_hip.linear(x, p, e, base)
                        torch.cuda.current_stream().synchronize()
                        nf12_hip_embedding_state[device] = (
                            p,
                            e,
                            row_p,
                            row_e,
                            base,
                            ids,
                            golden.to("cuda"),
                            x,
                            linear_golden.to("cuda"),
                            decode_golden,
                        )
            if not hasattr(nf12_hip_embedding_thread, "device"):
                nf12_hip_embedding_thread.device = nf12_hip_embedding_next_device[0] % 2
                nf12_hip_embedding_next_device[0] += 1
                nf12_hip_embedding_thread.stream = torch.cuda.Stream(
                    device=nf12_hip_embedding_thread.device
                )
            device = nf12_hip_embedding_thread.device

        torch.cuda.set_device(device)
        (
            packed,
            escapes,
            row_packed,
            row_escapes,
            base,
            ids,
            golden,
            linear_x,
            linear_golden,
            decode_golden,
        ) = (
            nf12_hip_embedding_state[device]
        )
        with torch.cuda.stream(nf12_hip_embedding_thread.stream):
            actual = nf12_hip.embedding(ids, packed, escapes, base)
            row_actual = nf12_hip.rowmajor_embedding(
                ids, row_packed, row_escapes, base
            )
            fused_fp32 = nf12_hip.decode_fp32(packed, escapes, base)
            wq_zero = torch.zeros_like(fused_fp32)
            fused_sub = nf12_hip.sub_fp32(packed, escapes, base, wq_zero)
            linear_actual = nf12_hip.linear(linear_x, packed, escapes, base)
            nf12_hip_embedding_thread.stream.synchronize()
            if not (
                torch.equal(actual.view(torch.int16), golden.view(torch.int16))
                and torch.equal(
                    row_actual.view(torch.int16), golden.view(torch.int16)
                )
                and torch.equal(
                    fused_fp32.view(torch.int32),
                    decode_golden.float().view(torch.int32),
                )
                and torch.equal(
                    fused_sub.view(torch.int32),
                    fused_fp32.view(torch.int32),
                )
            ):
                raise AssertionError(
                    "concurrent HIP NF12 embedding changed BF16 row bits"
                )
            if not torch.equal(
                linear_actual.view(torch.int16), linear_golden.view(torch.int16)
            ):
                raise AssertionError(
                    "concurrent HIP NF12 M16 linear changed BF16 output bits"
                )
        return True

    nf12_gate_ready = [False]

    def nf12_gate() -> bool:
        import gptqmodel_nfx.nf12 as nf12

        with nf12_lock:
            if not nf12_gate_ready[0]:
                nf12.load()
                for device in range(2):
                    with torch.cuda.device(device):
                        weight = torch.full((384, 5120), 0.015625,
                                            dtype=torch.bfloat16, device="cuda")
                        weight[0, 0] = -0.0
                        packed = nf12.encode(weight)
                        nf12.prepare_fp32_gate(packed)
                        x = torch.full((6, 5120), 0.125, device="cuda")
                        nf12.linear_fp32_staged_b1(x, packed)
                        nf12.linear_fp32(x[:1], packed)
                        # The replacement route uses a different Triton
                        # kernel. Compile it before workers race through the
                        # cache test; Triton's cold JIT is not this cache.
                        changed = nf12.encode(-weight)
                        packed.packed = changed.packed
                        packed.escapes = changed.escapes
                        packed.exp_base = changed.exp_base
                        nf12.linear_fp32(x[:1], packed)
                nf12_gate_ready[0] = True
            if not hasattr(nf12_thread, "device"):
                nf12_thread.device = nf12_next_device[0] % 2
                nf12_next_device[0] += 1
        torch.cuda.set_device(nf12_thread.device)
        weight = torch.full((384, 5120), 0.015625,
                            dtype=torch.bfloat16, device="cuda")
        weight[0, 0] = -0.0
        packed = nf12.encode(weight)
        nf12.prepare_fp32_gate(packed)
        x = torch.full((6, 5120), 0.125, device="cuda")
        staged = nf12.linear_fp32_staged_b1(x, packed)
        ordinary = nf12.linear_fp32(x[:1], packed)
        torch.cuda.current_stream().synchronize()
        if not (torch.equal(staged[0:1], ordinary)
                and bool(torch.all((staged - torch.nn.functional.linear(x, weight.float())).abs() < 1e-4))):
            raise AssertionError("concurrent NF12 gate preparation or B1 projection changed values")
        changed = nf12.encode(-weight)
        packed.packed = changed.packed
        packed.escapes = changed.escapes
        packed.exp_base = changed.exp_base
        fallback = nf12.linear_fp32(x[:1], packed)
        nf12.prepare_fp32_gate(packed)
        rebuilt = nf12.linear_fp32_staged_b1(x, packed)
        expected = torch.nn.functional.linear(x, -weight.float())
        torch.cuda.current_stream().synchronize()
        if not (bool(torch.all((fallback - expected[:1]).abs() < 1e-4))
                and bool(torch.all((rebuilt - expected).abs() < 1e-4))):
            raise AssertionError("concurrent NF12 gate cache used a replaced weight")
        return True

    def tensor_cache_revision() -> bool:
        regular = torch.zeros(16, device="cuda")
        before = (regular._version, regular.data_ptr(), regular.device,
                  regular.dtype, tuple(regular.shape), regular.is_inference())
        regular.copy_(torch.ones_like(regular))
        after = (regular._version, regular.data_ptr(), regular.device,
                 regular.dtype, tuple(regular.shape), regular.is_inference())
        if after[0] != before[0] + 1 or after[1:] != before[1:]:
            raise AssertionError("ordinary tensor cache revision did not track an in-place write")
        with torch.inference_mode():
            inferred = torch.zeros(16, device="cuda")
            if not inferred.is_inference():
                raise AssertionError("inference tensor was not marked as unversioned")
            try:
                inferred._version
            except RuntimeError:
                pass
            else:
                raise AssertionError("inference tensor unexpectedly exposed a version")
        return True

    def cholesky_inverse_out() -> None:
        from gptqmodel_torch.linalg._gpu_cholesky_inverse import cholesky_inverse, cholesky_inverse_supported

        devices = _cholesky_inverse_devices(torch)
        barrier = threading.Barrier(THREADS)
        cases = (
            (56, torch.float64), (129, torch.float64), (176, torch.float32),
            (1025, torch.float64), (1536, torch.float32), (2112, torch.float64),
            (3584, torch.float32),
        )

        def worker(rank: int) -> None:
            device = devices[rank % len(devices)]
            torch.cuda.set_device(device)
            stream = torch.cuda.Stream(device=device)
            barrier.wait(timeout=30)
            with torch.cuda.stream(stream):
                for iteration, (size, dtype) in enumerate(cases):
                    scale = float(2 ** (rank % 2 + iteration))
                    identity = torch.eye(size, dtype=dtype, device=device)
                    factor = identity * scale
                    expected = identity / (scale * scale)
                    if size > 64 and dtype == torch.float64:
                        factor[1, 0] = scale * 0.25
                        expected[0, 0] *= 1.0625
                        expected[0, 1] = expected[1, 0] = -0.25 / (scale * scale)
                    upper = bool(rank % 2)
                    if upper:
                        factor = factor.mT
                    assert not cholesky_inverse_supported(factor, out=factor.mT)
                    out = factor if iteration % 2 else torch.empty_like(factor)
                    version = out._version
                    assert cholesky_inverse(factor, upper=upper, out=out) is out
                    assert out._version == version + 1
                    assert torch.equal(out, expected)
                small = torch.eye(63, device=device)
                assert cholesky_inverse(small, out=small) is small
                assert torch.equal(small, torch.eye(63, device=device))
                for dtype in (torch.float32, torch.float64):
                    batch = 5
                    order = 48
                    scale = float(2 ** (rank % 2 + 1))
                    expected = (torch.eye(order, dtype=dtype, device=device) / (scale * scale)).expand(
                        batch, order, order,
                    ).contiguous()
                    upper = bool(rank % 2)
                    for alias in (False, True):
                        factor = (torch.eye(order, dtype=dtype, device=device) * scale).expand(
                            batch, order, order,
                        ).contiguous()
                        if upper:
                            factor = factor.mT
                        assert not cholesky_inverse_supported(factor, out=factor.mT)
                        out = factor if alias else torch.empty_like(factor)
                        version = out._version
                        assert cholesky_inverse(factor, upper=upper, out=out) is out
                        assert out._version == version + 1
                        assert torch.equal(out, expected)
                pair = (torch.eye(33, device=device) * 2.0).expand(2, 33, 33).contiguous()
                assert cholesky_inverse(pair, out=pair) is pair
                expected_pair = (torch.eye(33, device=device) * 0.25).expand(2, 33, 33)
                assert torch.equal(pair, expected_pair)

        with ThreadPoolExecutor(max_workers=THREADS) as pool:
            list(pool.map(worker, range(THREADS)))

    def embedding_row_gather() -> bool:
        # Quantized embeddings decode a lookup with per-token gathers on the
        # packed word row, the intra-word shift, and the scale/zero group. A
        # golden result for one fixed token set is computed once on the main
        # thread; every concurrent worker repeats the gathers and must match it
        # exactly, so a torn or cross-thread read is detected.
        vocab, dim, group_size = 4096, 128, 128
        num_groups = vocab // group_size
        state = {}

        def decode(weight, zeros, scales, groups, ids, device):
            tokens = torch.arange(vocab, device=device, dtype=torch.int32)
            word_of_token = torch.div(tokens, 8, rounding_mode="floor")
            shifts = tokens.remainder(8) * 4
            codes = (weight.index_select(0, word_of_token.index_select(0, ids))
                     >> shifts.index_select(0, ids).view(-1, 1)) & 0xF
            selected = groups.index_select(0, ids)
            return ((codes.to(torch.int16) - zeros.index_select(0, selected))
                    * scales.index_select(0, selected))

        if not hasattr(embedding_row_thread, "device"):
            # Clamp to the GPUs that exist. A host with one GPU used to be
            # handed `cuda:1` on the second probe, which reported
            # "invalid device ordinal" as an ERROR even though the API is fine.
            embedding_row_thread.device = embedding_row_next_device[0] % max(1, _gpu_count())
            embedding_row_next_device[0] += 1
        device = embedding_row_thread.device
        torch.cuda.set_device(device)

        with embedding_row_lock:
            if device not in state:
                weight = torch.randint(
                    0, 1 << 31, (vocab * 4 // 32, dim), dtype=torch.int32, device=device
                )
                zeros = torch.randint(0, 16, (num_groups, dim), dtype=torch.int16, device=device)
                scales = torch.rand(num_groups, dim, device=device, dtype=torch.float16)
                groups = torch.arange(vocab, device=device, dtype=torch.int32) // group_size
                ids = torch.randint(
                    0, vocab, (256,),
                    generator=torch.Generator(device=device).manual_seed(20261112),
                    device=device,
                )
                torch.cuda.synchronize()
                state[device] = (
                    weight, zeros, scales, groups, ids,
                    decode(weight, zeros, scales, groups, ids, device),
                )
            weight, zeros, scales, groups, ids, golden = state[device]

        got = decode(weight, zeros, scales, groups, ids, device)
        torch.cuda.current_stream().synchronize()
        if not bool(torch.equal(got, golden)):
            raise AssertionError("concurrent embedding row gather changed values")
        return True

    embedding_row_thread = threading.local()
    embedding_row_next_device = [0]
    embedding_row_lock = threading.Lock()

    awq_fp32_thread = threading.local()
    awq_fp32_next_device = [0]
    awq_fp32_lock = threading.Lock()
    awq_fp32_state = {}

    macaq_thread = threading.local()
    macaq_next_device = [0]
    macaq_lock = threading.Lock()
    macaq_state = {}

    macaq_flip_thread = threading.local()
    macaq_flip_next_device = [0]
    macaq_flip_lock = threading.Lock()

    def macaq_compiled_flips_rocm() -> bool:
        """Check concurrent first-use and repeated compiled sweeps on RDNA4."""
        from gptqmodel.quantization import macaq

        with macaq_flip_lock:
            if not hasattr(macaq_flip_thread, "device"):
                macaq_flip_thread.device = macaq_flip_next_device[0] % 2
                macaq_flip_next_device[0] += 1
                macaq_flip_thread.stream = torch.cuda.Stream(device=macaq_flip_thread.device)
            device = macaq_flip_thread.device
        torch.cuda.set_device(device)
        if not macaq._compiled_flip_supported(torch.device("cuda", device)):
            raise AssertionError("selected ROCm GPU cannot compile MACaQ flips")

        with torch.cuda.stream(macaq_flip_thread.stream), torch.no_grad():
            generator = torch.Generator(device=device).manual_seed(20261115)
            weight = torch.randn(16, 64, generator=generator, device="cuda")
            x = torch.randn(64, 64, generator=generator, device="cuda")
            hessian = x.T @ x
            initial, _, scale = macaq.mxfp4_rtn_signed_index(weight, 32)
            eager, compiled = initial.clone(), initial.clone()
            macaq.flip_refine_levels(eager, scale, weight, hessian, 4,
                                     compile_flip=False)
            # The default must use the serialized compiled sweep on gfx1201.
            macaq.flip_refine_levels(compiled, scale, weight, hessian, 4)
        macaq_flip_thread.stream.synchronize()
        if macaq._COMPILED_FLIP_SWEEP is None:
            raise AssertionError("default MACaQ flip path stayed eager")
        if not bool(torch.equal(eager, compiled)):
            raise AssertionError("concurrent compiled MACaQ flips changed packed codes")
        return True

    def macaq_triton_w4a4() -> bool:
        """Exercise prewarmed packed W4A4 inference on two worker devices."""
        from gptqmodel.utils.macaq_triton import (
            mxfp4_w4a4_linear,
            quantize_mxfp4,
            triton_mxfp4_available,
        )

        with macaq_lock:
            if not hasattr(macaq_thread, "device"):
                macaq_thread.device = macaq_next_device[0] % 2
                macaq_next_device[0] += 1
                macaq_thread.stream = torch.cuda.Stream(device=macaq_thread.device)
            device = macaq_thread.device
        torch.cuda.set_device(device)
        if not triton_mxfp4_available(torch.device("cuda", device)):
            raise AssertionError("selected GPU lacks the MACaQ Triton kernel")

        with macaq_lock:
            if device not in macaq_state:
                generator = torch.Generator(device=device).manual_seed(20261115)
                x = torch.randn(1, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
                weight = torch.randn(128, 128, generator=generator, device="cuda", dtype=torch.bfloat16)
                packed, scales = quantize_mxfp4(weight)
                pre_scale = torch.ones(128, device="cuda", dtype=torch.bfloat16)
                bh = torch.eye(32, device="cuda", dtype=torch.bfloat16)
                bias = torch.randn(128, generator=generator, device="cuda", dtype=torch.bfloat16)
                kwargs = {"pre_scale": pre_scale, "bh": bh, "bias": bias}
                # Compile both kernels serially before worker launches.
                expected = mxfp4_w4a4_linear(x, packed, scales, **kwargs)
                torch.cuda.current_stream().synchronize()
                macaq_state[device] = (x, packed, scales, kwargs, expected)
            x, packed, scales, kwargs, expected = macaq_state[device]

        with torch.cuda.stream(macaq_thread.stream), torch.inference_mode():
            output = mxfp4_w4a4_linear(x, packed, scales, **kwargs)
        macaq_thread.stream.synchronize()
        if not bool(torch.equal(output, expected)):
            raise AssertionError("concurrent MACaQ W4A4 inference changed output")
        return True

    lu_thread = threading.local()
    lu_worker_lock = threading.Lock()
    lu_worker_count = 0

    def native_linalg_lu() -> None:
        """Check all native LU entry points concurrently on two devices."""
        from gptqmodel_torch.linalg import _gpu_lu

        nonlocal lu_worker_count
        if not hasattr(lu_thread, "device"):
            with lu_worker_lock:
                worker = lu_worker_count
                lu_worker_count += 1
            lu_thread.device = torch.device("cuda", worker % 2)
            lu_thread.stream = torch.cuda.Stream(device=lu_thread.device)
            lu_thread.scale = float(2 ** (worker % 4))

        torch.cuda.set_device(lu_thread.device)
        with torch.cuda.stream(lu_thread.stream):
            identity = torch.eye(16, device=lu_thread.device).expand(128, -1, -1).clone()
            matrix = identity * lu_thread.scale
            expected = torch.ones((128, 16, 1), device=lu_thread.device)
            rhs = expected * lu_thread.scale
            unchecked = _gpu_lu.solve_ex(matrix, rhs)
            checked = _gpu_lu.solve(matrix, rhs)
            unchecked_inverse = _gpu_lu.inv_ex(matrix)
            checked_inverse = _gpu_lu.inv(matrix)
            expected_inverse = identity / lu_thread.scale
            short_matrix = torch.eye(8, device=lu_thread.device, dtype=torch.float64).expand(257, -1, -1)
            short_rhs = torch.ones((257, 8, 1), device=lu_thread.device, dtype=torch.float64)
            short_result, short_info = _gpu_lu.solve_ex(short_matrix, short_rhs)
            wide_matrix = torch.eye(44, device=lu_thread.device).expand(64, -1, -1)
            wide_rhs = torch.ones((64, 44, 1), device=lu_thread.device)
            wide_result = _gpu_lu.solve(wide_matrix, wide_rhs)
            large_matrix = torch.eye(8, device=lu_thread.device).expand(32768, -1, -1).clone()
            large_matrix *= lu_thread.scale
            large_rhs = torch.ones((32768, 8, 1), device=lu_thread.device) * lu_thread.scale
            large_result = _gpu_lu.solve(large_matrix, large_rhs)
            large_inverse = _gpu_lu.inv(
                torch.eye(9, device=lu_thread.device).expand(32768, -1, -1).clone() * lu_thread.scale
            )
            multi_rhs = torch.ones((128, 16, 40), device=lu_thread.device)
            multi_matrix = torch.eye(16, device=lu_thread.device).expand(128, -1, -1)
            multi_result = _gpu_lu.solve(multi_matrix * lu_thread.scale, multi_rhs * lu_thread.scale)
            packed = torch.empty((3, 16, 20), device=lu_thread.device, dtype=torch.float64)
            blocks = packed[..., :16]
            lower = torch.eye(16, device=lu_thread.device, dtype=torch.float64) * lu_thread.scale
            lower[1, 0] = lu_thread.scale / 2
            blocks.copy_(lower)
            lower_inverse, lower_info = _gpu_lu.inv_ex(blocks)
            lower[1, 0] = -lu_thread.scale / 2
            lower_expected = (lower / (lu_thread.scale ** 2)).expand_as(blocks)
        lu_thread.stream.synchronize()
        assert torch.equal(multi_result, multi_rhs)
        assert torch.equal(lower_inverse, lower_expected) and not lower_info.any().item()
        assert torch.equal(short_result, short_rhs) and not short_info.any().item()
        assert torch.equal(wide_result, wide_rhs)
        assert torch.equal(large_result, torch.ones((32768, 8, 1), device=lu_thread.device))
        assert torch.equal(
            large_inverse,
            (torch.eye(9, device=lu_thread.device) / lu_thread.scale).expand(32768, -1, -1),
        )

        assert torch.equal(unchecked.result, expected)
        assert torch.equal(checked, expected)
        assert torch.equal(unchecked_inverse.inverse, expected_inverse)
        assert torch.equal(checked_inverse, expected_inverse)
        assert not unchecked.info.any().item()
        assert not unchecked_inverse.info.any().item()
        assert not sys._is_gil_enabled()

    admm_thread = threading.local()
    admm_device_lock = threading.Lock()
    admm_worker_count = 0

    def admm_eigensolve_and_rank_update() -> None:
        """Check ADMM-Q's solver and PairSwap with independent oracles."""
        from gptqmodel.quantization.admmq import ADMMQ, _Grid
        from gptqmodel.quantization.config import ADMMQConfig

        nonlocal admm_worker_count
        if not hasattr(admm_thread, "device"):
            with admm_device_lock:
                worker_index = admm_worker_count
                admm_worker_count += 1
            admm_thread.device = worker_index % 2
            admm_thread.seed = worker_index
            admm_thread.stream = torch.cuda.Stream(device=admm_thread.device)

        device = admm_thread.device
        torch.cuda.set_device(device)
        generator = torch.Generator(device="cpu").manual_seed(admm_thread.seed)
        basis = torch.randn(128, 128, generator=generator, dtype=torch.float64)
        hessian = basis @ basis.T + torch.eye(128, dtype=torch.float64)
        shift = torch.arange(16, dtype=torch.float32) / 16
        row = torch.arange(128, dtype=torch.float32) / 128
        before = torch.ones((16, 128), dtype=torch.float32)
        expected_update = before - shift[:, None] * row[None, :]

        pair_generator = torch.Generator(device="cpu").manual_seed(admm_thread.seed)
        first_pair = torch.randperm(4, generator=pair_generator, device="cpu")[:2]
        expected_pair_update = torch.zeros((1, 4), device="cpu")
        expected_pair_update[:, first_pair] = 1.0
        config = ADMMQConfig(
            group_size=-1, offload=OffloadConfig(enabled=False), pairswap_rounds=1,
            pairswap_pairs=2, pairswap_batch=1, pairswap_seed=admm_thread.seed,
        )

        with torch.cuda.stream(admm_thread.stream), torch.inference_mode():
            eigenvalues, eigenvectors = torch.linalg.eigh(hessian.to(device))
            rebuilt = (eigenvectors * eigenvalues) @ eigenvectors.T
            gradient = before.to(device)
            gradient.addr_(shift.to(device), row.to(device), alpha=-1.0)
            actual_hessian = rebuilt.cpu()
            actual_update = gradient.cpu()

            solver = ADMMQ(torch.nn.Linear(4, 1, bias=False, device=device), qcfg=config)
            weight = torch.full((1, 4), 0.75, device=device)
            scale = torch.ones((1, 1), device=device)
            grid = _Grid(0, 4, scale, torch.zeros_like(scale), None, None, 7)
            actual_pair_update, flips = solver._pairswap(
                weight, torch.zeros_like(weight), torch.eye(4, device=device), [grid],
            )
            actual_pair_update = actual_pair_update.cpu()

        torch.testing.assert_close(actual_hessian, hessian, rtol=1e-9, atol=1e-9)
        torch.testing.assert_close(actual_update, expected_update, rtol=0, atol=0)
        torch.testing.assert_close(actual_pair_update, expected_pair_update, rtol=0, atol=0)
        if flips != 1:
            raise AssertionError(f"expected one PairSwap row update, got {flips}")

    magr_thread = threading.local()
    magr_worker_lock = threading.Lock()
    magr_workers_ready = threading.Barrier(THREADS, timeout=30)
    magr_worker_count = 0

    def magr_eigensolve_and_prox() -> None:
        from gptqmodel.quantization.magr import magr_preprocess
        from gptqmodel.utils.p2p import safe_move_to

        nonlocal magr_worker_count
        if not hasattr(magr_thread, "device"):
            with magr_worker_lock:
                index = magr_worker_count
                magr_worker_count += 1
            magr_thread.device = torch.device("cuda", index % 2)
            magr_thread.stream = torch.cuda.Stream(device=magr_thread.device)
            # Distinct exact weights let the test detect cross-worker results.
            magr_thread.value = float(index + 4)

        device = magr_thread.device
        torch.cuda.set_device(device)
        with torch.cuda.stream(magr_thread.stream):
            for dtype in (torch.float32, torch.float64):
                weight = torch.full((8, 129), magr_thread.value, dtype=dtype, device=device)
                hessian = torch.eye(129, dtype=dtype, device=device)
                magr_workers_ready.wait()
                actual = magr_preprocess(
                    weight, hessian, alpha=2.0, iterations=3, group_size=16, work_dtype=dtype,
                )
                # H=I resets each gradient step to the source. The optimal
                # clip reduces each equal magnitude by alpha / group width.
                expected = torch.full((8, 129), magr_thread.value - 0.125, dtype=dtype)
                expected[:, -1] = magr_thread.value - 2.0
                torch.testing.assert_close(safe_move_to(actual, "cpu"), expected, rtol=0, atol=0)

    quantease_thread = threading.local()
    quantease_device_lock = threading.Lock()
    quantease_worker_count = 0

    def quantease_coordinate_sweep() -> None:
        from gptqmodel.quantization.quantease import QuantEaseGrid, quantease_solve

        nonlocal quantease_worker_count
        if not hasattr(quantease_thread, "device"):
            with quantease_device_lock:
                device_index = quantease_worker_count % 2
                quantease_worker_count += 1
            quantease_thread.device = torch.device("cuda", device_index)
            torch.cuda.set_device(quantease_thread.device)
            quantease_thread.stream = torch.cuda.Stream(device=quantease_thread.device)

        device = quantease_thread.device
        scale = 2.0**26
        expected = torch.tensor([[scale, 0.0, 1.0, 0.0]])
        grids = [
            QuantEaseGrid(0, 1, torch.tensor([[scale]]), torch.zeros(1, 1), 1),
            QuantEaseGrid(1, 4, torch.ones(1, 1), torch.zeros(1, 1), 1),
        ]
        with torch.cuda.stream(quantease_thread.stream), torch.inference_mode():
            # Build a correlated Gram with a dead channel. The correction from
            # rounding the second weight pushes the third to the upper grid point.
            x = torch.tensor([[1.0, 1.0, 1.0, 0.0]], device=device)
            weight = torch.tensor([[scale, 0.3, 0.4, 0.4]], device=device)
            result = quantease_solve(weight, x.T @ x, grids, rounds=1, relax_projection=False)
            torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)

    signround_indices = iter(range(THREADS * ITERS))
    signround_lock = threading.Lock()

    def signround_autograd() -> None:
        """Train independent SignRound layers on overlapping worker streams."""
        from gptqmodel.quantization.signround import signround_train

        with signround_lock:
            index = next(signround_indices)
        device = torch.device("cuda", index % 2)
        torch.cuda.set_device(device)
        stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            weight = torch.tensor([[-1.0, 0.25, 14.0]], device=device)
            x = torch.eye(3, device=device)
            result = signround_train(
                weight, x, group_size=-1, iters=4, batch_size=3,
                learning_rate=0.2, use_best_mse=False,
            )
            # With an integer unit scale the sign update drives the middle
            # offset while either exact endpoint starts with zero error.
            if result.steps != 4 or not (0.0 < result.v[0, 1].item() <= 0.5):
                raise AssertionError("SignRound did not learn the expected rounding direction")
            reconstructed = (result.codes.float() - result.zeros) * result.scales
            torch.testing.assert_close(result.quantized_weight, reconstructed, rtol=0, atol=0)
            observed_loss = (x.double() @ (reconstructed.double() - weight.double()).T).square().mean()
            if not math.isclose(result.best_loss, observed_loss.item(), rel_tol=1e-6):
                raise AssertionError("SignRound reported a different loss from its decoded grid")

    drq_indices = iter(range(THREADS * ITERS))
    drq_lock = threading.Lock()
    drq_ready = threading.Barrier(THREADS, timeout=30)

    def drq_refinement() -> None:
        from gptqmodel.quantization.drq import refine_drq

        with drq_lock:
            index = next(drq_indices)
        device = torch.device("cuda", index % 2)
        torch.cuda.set_device(device)
        with torch.cuda.stream(torch.cuda.Stream(device=device)), torch.inference_mode():
            for width, dtype in ((16, torch.float32), (257, torch.float64)):
                row = index % width
                weight = torch.zeros((width, width), dtype=dtype, device=device)
                weight[row, 0] = 0.75
                codes = torch.zeros_like(weight, dtype=torch.long)
                scales = torch.ones((width, 1), dtype=dtype, device=device)
                zeros = torch.zeros_like(scales)
                drq_ready.wait()
                result = refine_drq(
                    weight=weight, codes=codes, scales=scales, zeros=zeros,
                    g_idx=None, bits=4, group_size=-1, rows=None, alpha=0.5,
                    beta=1.0, rounds=1, shortlist=8, fractions=(1.0,),
                    tolerance=0, work_dtype=dtype,
                )
                codes[row, 0] = 1
                torch.testing.assert_close(result.codes, codes, rtol=0, atol=0)
                torch.testing.assert_close(result.weight, codes.to(dtype), rtol=0, atol=0)
                if not math.isclose(result.diagnostics["final_j"], 0.09375, rel_tol=1e-6):
                    raise AssertionError("DRQ returned the wrong objective for a rank-one residual")

    drq_capture_indices = iter(range(THREADS * ITERS))
    drq_capture_lock = threading.Lock()
    drq_capture_ready = threading.Barrier(THREADS, timeout=30)

    def drq_capture_rows() -> None:
        from gptqmodel.quantization.drq import DRQCapture, _row_priority

        with drq_capture_lock:
            index = next(drq_capture_indices)
        device = torch.device("cuda", index % 2)
        torch.cuda.set_device(device)
        capacity = 32
        capture = DRQCapture(8, capacity=capacity)
        keep = torch.argsort(_row_priority(torch.arange(128), capture.seed), stable=True)[:capacity]
        assert bool((keep < 64).any()) and bool((keep >= 64).any())
        old = torch.arange(64 * 8, dtype=torch.float64).reshape(64, 8) + index + 2**-40
        new = torch.arange(64, dtype=torch.float16).unsqueeze(1).expand(-1, 8) + index
        expected = torch.cat((old, new.float())).index_select(0, keep)
        with torch.cuda.stream(torch.cuda.Stream(device=device)), torch.inference_mode():
            capture.add(old.to(device))
            incoming = new.to(device)
            drq_capture_ready.wait()
            capture.add(incoming)
            torch.testing.assert_close(capture.finalize(), expected, rtol=0, atol=0)

    svd_thread = threading.local()
    svd_device_lock = threading.Lock()
    svd_worker_count = 0

    def native_gpu_svd_and_pinv() -> None:
        """Exercise native decompositions on per-worker CUDA/HIP streams."""
        from gptqmodel_torch.linalg import _gpu_svd

        nonlocal svd_worker_count
        if not hasattr(svd_thread, "device"):
            with svd_device_lock:
                index = svd_worker_count
                svd_worker_count += 1
            svd_thread.device = torch.device("cuda", index % 2)
            svd_thread.stream = torch.cuda.Stream(device=svd_thread.device)
            svd_thread.generator = torch.Generator().manual_seed(index)

        device = svd_thread.device
        torch.cuda.set_device(device)
        for shape in ((3, 8, 8), (3, 4, 64, 64), (4, 16, 224)):
            matrix = torch.randn(shape, generator=svd_thread.generator)
            if shape[-2] == shape[-1]:
                matrix += (2.0 * shape[-1] ** 0.5) * torch.eye(shape[-1])
            expected = torch.linalg.pinv(matrix.double()).float()
            with torch.cuda.stream(svd_thread.stream):
                gpu_matrix = matrix.to(device)
                factors = _gpu_svd.svd(gpu_matrix, full_matrices=False)
                inverse = _gpu_svd.pinv(gpu_matrix)
                rebuilt = (factors.U.double() * factors.S[..., None, :]) @ factors.Vh.double()
                actual = rebuilt.float().cpu()
                actual_inverse = inverse.cpu()
            torch.testing.assert_close(actual, matrix, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(actual_inverse, expected, rtol=1e-6, atol=1e-6)
        # The FP64 path uses the same binding and must stay GIL-free too.
        double = torch.randn((8, 64, 32), generator=svd_thread.generator, dtype=torch.float64)
        with torch.cuda.stream(svd_thread.stream):
            gpu_double = double.to(device)
            factors = _gpu_svd.svd(gpu_double, full_matrices=False)
            inverse = _gpu_svd.pinv(gpu_double)
            rebuilt = (factors.U * factors.S[..., None, :]) @ factors.Vh
            actual = rebuilt.cpu()
            actual_inverse = inverse.cpu()
        torch.testing.assert_close(actual, double, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(actual_inverse, torch.linalg.pinv(double), rtol=1e-12, atol=1e-12)
        if sys._is_gil_enabled():
            raise AssertionError("native Jacobi extension enabled the GIL")

    qr_thread = threading.local()
    qr_worker_lock = threading.Lock()
    qr_worker_count = 0

    def native_qr() -> bool:
        from gptqmodel_torch.linalg._gpu_qr import qr

        nonlocal qr_worker_count
        if not hasattr(qr_thread, "stream"):
            with qr_worker_lock:
                worker = qr_worker_count
                qr_worker_count += 1
            qr_thread.index = worker % 2
            qr_thread.generator = torch.Generator(device="cpu").manual_seed(worker)
            qr_thread.stream = torch.cuda.Stream(device=qr_thread.index)

        torch.cuda.set_device(qr_thread.index)
        cases = (
            ((3, 64, 64), "reduced"),
            ((3, 128, 64), "reduced"),
            ((3, 384, 48), "reduced"),
            ((432, 16), "reduced"),
            ((512, 512), "reduced"),
            ((8, 31, 64), "reduced"),
            ((8, 64, 128), "complete"),
            ((8, 96, 32), "complete"),
        )
        for shape, mode in cases:
            matrix = torch.randn(shape, generator=qr_thread.generator, dtype=torch.float64)
            with torch.cuda.stream(qr_thread.stream):
                q, r = qr(matrix.to(qr_thread.index), mode=mode)
                q, r = q.cpu(), r.cpu()
            torch.testing.assert_close(q @ r, matrix, rtol=1e-12, atol=1e-12)
        if sys._is_gil_enabled():
            raise AssertionError("native QR reenabled the GIL")
        return True

    norm_thread = threading.local()
    norm_device_lock = threading.Lock()
    norm_worker_count = 0

    def native_vector_norm() -> None:
        """Check independent row and full reductions on per-worker streams."""
        from gptqmodel_torch.linalg._gpu_dispatch import try_gpu
        from gptqmodel_torch.linalg._gpu_vector_norm import range_safe_vector_norm_rows

        nonlocal norm_worker_count
        if not hasattr(norm_thread, "device"):
            with norm_device_lock:
                worker_index = norm_worker_count
                norm_worker_count += 1
            norm_thread.device = worker_index % 2
            norm_thread.value = 1 + worker_index
            norm_thread.stream = torch.cuda.Stream(device=norm_thread.device)

        torch.cuda.set_device(norm_thread.device)
        with torch.cuda.stream(norm_thread.stream):
            x = torch.full((4096, 4096), norm_thread.value, device="cuda", dtype=torch.float32)
            global_norm = try_gpu("vector_norm", x)
            rows = torch.full((128, 6144), norm_thread.value, device="cuda", dtype=torch.float32)
            row_norm = try_gpu("vector_norm", rows, ord=float("inf"), dim=-1)
            feature_matrix = torch.full(
                (12288, 128), norm_thread.value, device="cuda", dtype=torch.float16
            )
            feature_norm = try_gpu(
                "vector_norm",
                feature_matrix,
                ord=2,
                dim=0,
                dtype=torch.float32,
            )
            if global_norm is None or row_norm is None or feature_norm is None:
                raise AssertionError("native vector norm did not dispatch")
            actual_global = global_norm.cpu()
            actual_row = row_norm.cpu()
            actual_feature = feature_norm.cpu()
            padded = torch.full((16384, 137), norm_thread.value, device="cuda", dtype=torch.float32)
            operand = padded[:, 3:-3].mT
            operand[0].zero_()
            operand[0, 0] = 2.0**70
            actual_transposed = range_safe_vector_norm_rows(operand).cpu()
        norm_thread.stream.synchronize()
        torch.testing.assert_close(actual_global, torch.tensor(norm_thread.value * 4096.0), rtol=0, atol=0)
        torch.testing.assert_close(actual_row, torch.full((128,), float(norm_thread.value)), rtol=0, atol=0)
        torch.testing.assert_close(
            actual_feature,
            torch.full(
                (128,),
                norm_thread.value * math.sqrt(12288),
                dtype=torch.float32,
            ),
            rtol=1e-6,
            atol=1e-6,
        )
        expected = torch.full((131,), 128.0 * norm_thread.value, dtype=torch.float64)
        expected[0] = 2.0**70
        torch.testing.assert_close(actual_transposed, expected, rtol=0, atol=0)

    def awq_fp32_dequantize() -> bool:
        """Exercise the shared AWQ FP32 dense fallback on two worker devices."""
        from gptqmodel.quantization.awq.utils.packing_utils import dequantize_gemm

        with awq_fp32_lock:
            if not hasattr(awq_fp32_thread, "device"):
                awq_fp32_thread.device = awq_fp32_next_device[0] % 2
                awq_fp32_next_device[0] += 1
            device = awq_fp32_thread.device
        torch.cuda.set_device(device)

        with awq_fp32_lock:
            if device not in awq_fp32_state:
                # Eight one-codes per packed word; every decoded weight equals
                # its FP32 scale. Both values would be lost through FP16.
                qweight = torch.full((128, 16), 0x11111111, device="cuda", dtype=torch.int32)
                qzeros = torch.zeros((1, 16), device="cuda", dtype=torch.int32)
                scales = torch.empty((1, 128), device="cuda", dtype=torch.float32)
                scales[:, ::2] = 1e-40
                scales[:, 1::2] = 65536.0
                awq_fp32_state[device] = (qweight, qzeros, scales)
            qweight, qzeros, scales = awq_fp32_state[device]

        with torch.inference_mode():
            weight = dequantize_gemm(qweight, qzeros, scales, 4, 128)
        torch.cuda.current_stream().synchronize()
        if weight.dtype != torch.float32 or not torch.equal(weight, scales.expand(128, 128)):
            raise AssertionError("concurrent AWQ FP32 dequantization changed checkpoint scales")
        return True

    cholesky_thread = threading.local()
    cholesky_lock = threading.Lock()
    next_cholesky_device = 0

    def gpu_cholesky() -> None:
        """Run native Cholesky across independent GPU streams."""
        nonlocal next_cholesky_device

        from gptqmodel_torch.linalg._gpu_cholesky import cholesky_ex, cholesky_ex_supported

        if not hasattr(cholesky_thread, "device"):
            with cholesky_lock:
                cholesky_thread.device = next_cholesky_device % 2
                next_cholesky_device += 1
            cholesky_thread.stream = torch.cuda.Stream(device=cholesky_thread.device)

        device = cholesky_thread.device
        stream = cholesky_thread.stream
        torch.cuda.set_device(device)
        with torch.cuda.stream(stream):
            # This order exercises diagonal, panel, and update launches.
            # A known bidiagonal factor supplies an independent oracle.
            size = 640
            eye = torch.eye(size, dtype=torch.float64, device=device)
            lower = 2 * eye + 0.25 * eye.roll(1, dims=0).tril(-1)
            matrix = lower @ lower.mT
            tiny = matrix[:16, :16].contiguous()
            small = matrix[:22, :22].float().contiguous()
            small_batch = matrix[:7, :7].expand(9, -1, -1).contiguous()
            medium_batch = matrix[:39, :39].expand(5, -1, -1).contiguous()
            large_batch = matrix[:64, :64].expand(65, -1, -1).contiguous()
            for source in (small_batch, medium_batch, large_batch):
                width = source.shape[-1]
                expected = lower[:width, :width].expand_as(source)
                result = cholesky_ex(source, check_errors=cholesky_ex_supported(source, check_errors=True))
                torch.testing.assert_close(result.L, expected, atol=1e-14, rtol=1e-14)
                assert not result.info.any().item()
            assert cholesky_ex_supported(tiny, check_errors=True) and cholesky_ex_supported(matrix)
            actual, info = cholesky_ex(matrix)
            torch.testing.assert_close(actual, lower, atol=1e-14, rtol=1e-14)
            assert info.item() == 0
            fp32 = matrix.float()
            if cholesky_ex_supported(fp32, upper=True):
                upper, status = cholesky_ex(fp32, upper=True)
                torch.testing.assert_close(upper, lower.mT.float(), atol=0, rtol=0)
                assert status.item() == 0
            torch.testing.assert_close(cholesky_ex(tiny, check_errors=True).L, lower[:16, :16], atol=1e-14, rtol=1e-14)
            torch.testing.assert_close(cholesky_ex(small, check_errors=True).L, lower[:22, :22].float(), atol=0, rtol=0)
            tile40 = matrix[:40, :40].float().contiguous()
            tile56 = matrix[:56, :56].float().contiguous()
            torch.testing.assert_close(
                cholesky_ex(tile40, check_errors=True).L, lower[:40, :40].float(), atol=0, rtol=0
            )
            torch.testing.assert_close(
                cholesky_ex(tile56, upper=True, check_errors=True).L,
                lower[:56, :56].mT.float(),
                atol=0,
                rtol=0,
            )
        stream.synchronize()

    awq_tiled_thread = threading.local()
    awq_tiled_next_device = [0]
    awq_tiled_lock = threading.Lock()
    awq_tiled_state = {}

    def awq_tiled_dequantize() -> bool:
        """Check bounded tiles and partial groups against independent weights."""
        from gptqmodel.quantization.awq.utils.packing_utils import dequantize_gemm

        with awq_tiled_lock:
            if not hasattr(awq_tiled_thread, "device"):
                awq_tiled_thread.device = awq_tiled_next_device[0] % 2
                awq_tiled_next_device[0] += 1
                awq_tiled_thread.stream = torch.cuda.Stream(device=awq_tiled_thread.device)
            device = awq_tiled_thread.device
        torch.cuda.set_device(device)

        with awq_tiled_lock:
            if device not in awq_tiled_state:
                rows, columns = 1100, 2048
                # Packed lanes 8,9,A,B,C,D,E,F decode in AWQ natural order.
                differences = torch.tensor([-2, 2, -1, 3, 0, 4, 1, 5], dtype=torch.float64)
                differences = differences.repeat(columns // 8)
                cases = []
                for group_size in (128, -1):
                    group = rows if group_size == -1 else group_size
                    groups = (rows + group - 1) // group
                    row_ids = torch.arange(rows) // group
                    qweight = torch.full(
                        (rows, columns // 8), 0xFEDCBA98 - 2**32, dtype=torch.int32, device="cuda"
                    )
                    qzeros = torch.full(
                        (groups, columns // 8), 0xAAAAAAAA - 2**32, dtype=torch.int32, device="cuda"
                    )
                    for dtype in (torch.float16, torch.bfloat16, torch.float32):
                        scales = ((torch.arange(groups)[:, None] + 1).expand(groups, columns) / 8).to(dtype)
                        if dtype == torch.float32:
                            scales[:, 0] = 1e-40
                            scales[:, 1] = 65536.0
                        golden = (differences * scales.double()[row_ids]).to(dtype).to("cuda")
                        cases.append((qweight, qzeros, scales.to("cuda"), group_size, golden))
                torch.cuda.current_stream().synchronize()
                awq_tiled_state[device] = cases
            cases = awq_tiled_state[device]

        with torch.cuda.stream(awq_tiled_thread.stream), torch.inference_mode():
            for qweight, qzeros, scales, group_size, golden in cases:
                weight = dequantize_gemm(qweight, qzeros, scales, 4, group_size)
                awq_tiled_thread.stream.synchronize()
                if weight.dtype != scales.dtype or not torch.equal(weight, golden):
                    raise AssertionError("concurrent AWQ tiled dequantization changed decoded weights")
        return True

    gptq_scale_thread = threading.local()
    gptq_scale_next_device = [0]
    gptq_scale_lock = threading.Lock()

    def gptq_scale_storage_guard() -> bool:
        """Check FP16 scale cast decisions from concurrent pack workers."""
        from gptqmodel.nn_modules.qlinear import _scales_for_storage

        with gptq_scale_lock:
            if not hasattr(gptq_scale_thread, "device"):
                gptq_scale_thread.device = gptq_scale_next_device[0] % 2
                gptq_scale_next_device[0] += 1
            device = gptq_scale_thread.device
        torch.cuda.set_device(device)

        valid = torch.tensor([65504.0, 65505.0, 2.0**-24, 0.0], device="cuda")
        stored = _scales_for_storage(valid, name="valid.scales")
        expected = torch.tensor([65504.0, 65504.0, 2.0**-24, 0.0], device="cuda", dtype=torch.float16)
        invalid = torch.tensor([float("nan"), 65520.0, 1e-40], device="cuda")
        try:
            _scales_for_storage(invalid, name="invalid.scales")
        except ValueError as exc:
            message = str(exc)
        else:
            raise AssertionError("concurrent GPTQ scale guard accepted invalid scales")
        torch.cuda.current_stream().synchronize()
        if not torch.equal(stored, expected):
            raise AssertionError("concurrent GPTQ scale guard changed valid scales")
        if not all(part in message for part in (
            "source nonfinite=1", "cast overflow=1", "cast underflow=1"
        )):
            raise AssertionError(f"concurrent GPTQ scale guard misclassified scales: {message}")
        return True

    scale_floor_thread = threading.local()
    scale_floor_lock = threading.Lock()
    scale_floor_next_device = [0]

    def gptq_weight_scale_floor() -> bool:
        """Check bounded MSE scales and normalized-domain floors concurrently."""
        from gptqmodel.quantization.config import GPTQConfig
        from gptqmodel.quantization.quantizer import Quantizer, _floor_scale_for_storage

        with scale_floor_lock:
            if not hasattr(scale_floor_thread, "device"):
                scale_floor_thread.device = scale_floor_next_device[0] % 2
                scale_floor_next_device[0] += 1
        torch.cuda.set_device(scale_floor_thread.device)
        raw = torch.tensor([0.0, 1e-40, 2.0**-24, 2.0**-23, -1.0], device="cuda")
        bounded = _floor_scale_for_storage(raw)
        expected = torch.tensor([2.0**-24, 2.0**-24, 2.0**-24, 2.0**-23, -1.0], device="cuda")
        if not torch.equal(bounded, expected):
            raise AssertionError("concurrent weight scale floor changed its bounds")
        unit = torch.tensor([-0.75, -0.5, 0.0, 0.5, 0.75], device="cuda").repeat(8, 26)[:, :128]
        for sym in (False, True):
            for factor in (1.0, 8.0):
                scale_min = torch.full((8,), 2.0**-24 * factor, device="cuda")
                weight = unit * scale_min.unsqueeze(1)
                qcfg = GPTQConfig(bits=4, group_size=128, sym=sym, mse=2.4, offload=OffloadConfig(enabled=False))
                quantizer = Quantizer(qcfg)
                quantizer.configure(perchannel=True)
                quantizer.find_params(weight, weight=True, scale_min=scale_min)
                output = quantizer.quantize(weight)
                torch.cuda.current_stream().synchronize()
                if not torch.equal(quantizer.scale.flatten(), scale_min):
                    raise AssertionError("concurrent MSE search lost the weight scale floor")
                if not torch.equal(output, unit.round() * scale_min.unsqueeze(1)):
                    raise AssertionError("concurrent bounded MSE quantization changed codes")
        return True

    affine_fit_thread = threading.local()
    affine_fit_lock = threading.Lock()
    affine_fit_next_device = [0]

    def paro_affine_fit() -> bool:
        """Qualify reduced-precision extrema, grid fitting and pseudo quantization."""
        from gptqmodel.quantization.paro.optimization import _calc_affine_qparams, pseudo_quantize_dequant

        with affine_fit_lock:
            if not hasattr(affine_fit_thread, "device"):
                affine_fit_thread.device = affine_fit_next_device[0] % 2
                affine_fit_next_device[0] += 1
        torch.cuda.set_device(affine_fit_thread.device)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            # These exact source values give unambiguous integer zero points.
            expected_zero = torch.tensor([[8], [9], [8], [0], [15], [0]], device="cuda")
            oracle_scale = torch.tensor(
                [[2.0], [0.1982421875 / 6], [32768.0 / 7], [1.0 / 15], [1.0 / 15], [1e-5]],
                dtype=torch.float64, device="cuda",
            )
            for dtype in (torch.float16, torch.bfloat16, torch.float32):
                weight = torch.tensor(
                    [[-16.0, 14.0], [-0.26171875, 0.1982421875], [-32768.0, 32768.0],
                     [1.0, 1.0], [-1.0, -1.0], [0.0, 0.0]],
                    dtype=dtype, device="cuda",
                ).repeat(1, 64)
                scale, negative_zero = _calc_affine_qparams(weight, bits=4, group_size=128)
                expected_codes = (weight.double() / oracle_scale).round().add(expected_zero).clamp(0, 15)
                codes = (weight.float() / scale).round().sub(negative_zero).clamp(0, 15)
                expected = ((expected_codes.float() - expected_zero) * oracle_scale.float()).to(dtype)
                actual = pseudo_quantize_dequant(weight, bits=4, group_size=128, sym=False, use_ste=False)
                stream.synchronize()
                if scale.dtype != torch.float32 or not torch.equal(-negative_zero, expected_zero):
                    raise AssertionError("concurrent affine fit changed qparam precision or integer zero points")
                torch.testing.assert_close(scale.double(), oracle_scale, rtol=1e-6, atol=1e-6)
                if not torch.equal(codes, expected_codes) or not torch.equal(actual, expected):
                    raise AssertionError("concurrent affine fit changed codes or rounded outputs")
        return True

    vqround_thread = threading.local()
    vqround_lock = threading.Lock()
    vqround_next_device = [0]

    def vqround_codebook() -> bool:
        from gptqmodel.quantization.vqround import vector_quantize_rounding

        with vqround_lock:
            if not hasattr(vqround_thread, "device"):
                vqround_thread.device = vqround_next_device[0] % 2
                vqround_next_device[0] += 1
        torch.cuda.set_device(vqround_thread.device)
        if not hasattr(vqround_thread, "stream"):
            vqround_thread.stream = torch.cuda.Stream()
        with torch.cuda.stream(vqround_thread.stream):
            residual = torch.tensor([[0.25, 0.75, 0.5, 0.5, 0.75, 0.25]], device="cuda")
            encoded = vector_quantize_rounding(
                residual, vector_dim=2, codebook_size=2, kmeans_iters=3, chunk_elements=4,
            )
            if encoded.labels.tolist() != [0, 0, 1]:
                raise AssertionError("concurrent VQRound changed the centroid assignment")
            values = [math.log((value + 0.1) / (1.1 - value)) for value in (0.25, 0.75)]
            expected = torch.tensor([[values[0] / 2, values[1] / 2], values[::-1]], device="cuda")
            torch.testing.assert_close(encoded.centers, expected, atol=1e-7, rtol=1e-6)
        return True

    gptvq_thread = threading.local()
    gptvq_worker_lock = threading.Lock()
    gptvq_workers = 0

    def gptvq_covariance_inverse() -> None:
        from gptqmodel.quantization.gptvq import _invert_covariance

        nonlocal gptvq_workers
        if not hasattr(gptvq_thread, "device"):
            with gptvq_worker_lock:
                worker = gptvq_workers
                gptvq_workers += 1
            gptvq_thread.device = worker % 2
            gptvq_thread.scale = float(2 ** worker)
            gptvq_thread.stream = torch.cuda.Stream(device=gptvq_thread.device)

        device = gptvq_thread.device
        scale = gptvq_thread.scale
        torch.cuda.set_device(device)
        with torch.cuda.stream(gptvq_thread.stream):
            for dtype in (torch.float32, torch.float64):
                # The nonsingular inverse is exactly [[1,-1],[-1,2]] / scale.
                # The singular block has eigenvalues 2 and 0 and uses the first ridge.
                matrices = torch.tensor(
                    [[2, 1], [1, 1]], dtype=dtype, device=device,
                ).repeat(128, 1, 1) * scale
                matrices[-1] = torch.diag(matrices.new_tensor([2 * scale, 0]))
                expected = torch.tensor(
                    [[1, -1], [-1, 2]], dtype=dtype, device=device,
                ).repeat(128, 1, 1) / scale
                expected[-1] = torch.diag(expected.new_tensor([1 / (2 + 1e-6), 1e6])) / scale
                actual = _invert_covariance(matrices)
                torch.testing.assert_close(actual, expected, rtol=1e-6, atol=0.0)
        gptvq_thread.stream.synchronize()
        assert not sys._is_gil_enabled()

    vptq_segment_thread = threading.local()
    vptq_segment_lock = threading.Lock()
    vptq_segment_next_device = [0]
    vptq_segment_state = {}

    def vptq_segment_sum() -> bool:
        """Qualify the local VPTQ k-means segment reduction under concurrency."""
        from gptqmodel.quantization.vptq import _deterministic_segment_sum

        with vptq_segment_lock:
            if not vptq_segment_state:
                generator = torch.Generator().manual_seed(4172)
                num_buckets, num_rows, vector_len = 64, 4096, 8
                # Leave the last 16 buckets empty so the probe also covers the
                # ``result[nonzero] = totals`` path.
                index = torch.randint(0, num_buckets - 16, (num_rows,), generator=generator)
                source = torch.randn((num_rows, vector_len), generator=generator)
                weights = torch.randn((num_rows,), generator=generator)
                vptq_segment_state.update(
                    index=index,
                    source=source,
                    weights=weights,
                    reference_sums=torch.zeros(
                        (num_buckets, vector_len), dtype=torch.float64
                    ).index_add_(0, index, source.double()),
                    reference_counts=torch.zeros(
                        num_buckets, dtype=torch.float64
                    ).index_add_(0, index, weights.double()),
                    used=torch.bincount(index, minlength=num_buckets) > 0,
                )
            if not hasattr(vptq_segment_thread, 'device'):
                vptq_segment_thread.device = vptq_segment_next_device[0] % 2
                vptq_segment_next_device[0] += 1
        device = vptq_segment_thread.device
        torch.cuda.set_device(device)
        if not hasattr(vptq_segment_thread, 'stream'):
            vptq_segment_thread.stream = torch.cuda.Stream(device=device)
        stream = vptq_segment_thread.stream
        with torch.cuda.stream(stream):
            index = vptq_segment_state['index'].to(device)
            source = vptq_segment_state['source'].to(device)
            weights = vptq_segment_state['weights'].to(device)
            sums = _deterministic_segment_sum(64, index, source)
            counts = _deterministic_segment_sum(64, index, weights)
            repeated = _deterministic_segment_sum(64, index, source)
            stream.synchronize()
        reference_sums = vptq_segment_state['reference_sums'].to(device)
        reference_counts = vptq_segment_state['reference_counts'].to(device)
        used = vptq_segment_state['used'].to(device)
        if not torch.equal(sums, repeated):
            raise AssertionError('concurrent VPTQ segment sum is not repeatable')
        if torch.are_deterministic_algorithms_enabled():
            raise AssertionError('VPTQ segment sum enabled global deterministic algorithms')
        for actual, reference in ((sums, reference_sums), (counts, reference_counts)):
            relative = (actual.double() - reference).norm() / reference.norm()
            if relative.item() >= 1e-6:
                raise AssertionError('concurrent VPTQ segment sum changed its reduction')
            if not torch.equal(actual[~used], torch.zeros_like(actual[~used])):
                raise AssertionError('concurrent VPTQ segment sum filled an empty bucket')
        return True

    def turboquant_hadamard() -> bool:
        """Qualify the Hadamard butterfly used by the KV-cache rotation."""
        from gptqmodel.utils.turboquant import _hadamard

        x = torch.randn(4, 8, 64, device="cuda")
        y = _hadamard(x)
        return bool(
            torch.isfinite(y).all()
            and torch.allclose(y.norm(dim=-1), x.norm(dim=-1) * 8, rtol=1e-5, atol=1e-5)
        )

    def turboquant_bucketize() -> bool:
        values = torch.randn(4096, 64, device="cuda")
        bounds = torch.linspace(-0.5, 0.5, 15, device="cuda")
        indices = torch.bucketize(values, bounds)
        return bool(indices.min() >= 0 and indices.max() < 16)

    def turboquant_bitpack() -> bool:
        from gptqmodel.utils.turboquant import _pack_codes, _unpack_codes

        codes = torch.randint(0, 8, (8, 4, 65), device="cuda", dtype=torch.int64)
        packed = _pack_codes(codes, 3)
        return torch.equal(_unpack_codes(packed, 3, 65), codes)

    def fp32_exponent_view() -> None:
        expected = torch.tensor([math.ldexp(1.0, e) for e in range(-126, 127)], dtype=torch.float32)
        for device_index in (0, 1):
            with torch.cuda.device(device_index):
                exponents = torch.arange(1, 254, dtype=torch.int32, device="cuda")
                bits = torch.bitwise_left_shift(exponents, 23)
                powers = bits.view(torch.float32)
                if powers.data_ptr() != bits.data_ptr() or not torch.equal(powers.cpu(), expected):
                    raise AssertionError("FP32 exponent view changed its values or storage")

    def turboquant_trapezoid() -> bool:
        x = torch.linspace(-1.0, 1.0, 4097, dtype=torch.float64, device="cuda")
        density = (1.0 - x.square()).clamp_min(0.0).pow(2.0)
        cdf = torch.cumulative_trapezoid(density, x)
        total = torch.trapezoid(density, x)
        return bool(torch.isfinite(total) and total > 0 and torch.isfinite(cdf).all())

    def turboquant_searchsorted() -> bool:
        sorted_values = torch.linspace(-1.0, 1.0, 4097, dtype=torch.float64, device="cuda")
        query = torch.linspace(-1.1, 1.1, 4096, dtype=torch.float64, device="cuda")
        indices = torch.searchsorted(sorted_values, query)
        return bool(indices.min() >= 0 and indices.max() <= sorted_values.numel())

    def turboquant_codebook() -> bool:
        from gptqmodel.utils.turboquant import _lloyd_max_centroids

        centroids, bounds = _lloyd_max_centroids(64, 3, "beta")
        return bool(
            len(centroids) == 8
            and len(bounds) == 7
            and all(-1.0 <= value <= 1.0 for value in centroids)
        )

    def turboquant_cache() -> bool:
        from gptqmodel import KVBitsConfig
        from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
        from gptqmodel.utils.turboquant import TurboQuantConfig, make_turboquant_cache

        config = LlamaConfig(
            vocab_size=32,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            max_position_embeddings=64,
        )
        cache = make_turboquant_cache(
            config, TurboQuantConfig(bits=KVBitsConfig(4, 3))
        )
        key = torch.randn(1, 2, 1, 32, device="cuda")
        value = torch.randn_like(key)
        expected_keys, expected_values = cache.update(key, value, 0)
        scales = torch.tensor([2.0**80, 2.0**-80], device=key.device).view(1, 1, 2, 1)
        keys, values = cache.update(key * scales, value * scales, 0)
        return (
            cache.get_seq_length() == 3
            and torch.allclose(keys[..., 1:, :] / scales, expected_keys.expand_as(keys[..., 1:, :]))
            and torch.allclose(values[..., 1:, :] / scales, expected_values.expand_as(values[..., 1:, :]))
        )

    nf12_prefill_ready = [False]
    nf12_prefill_weights = {}

    def nf12_prefill_gate() -> bool:
        import gptqmodel_nfx.nf12 as nf12

        with nf12_lock:
            if not nf12_prefill_ready[0]:
                nf12.load()
                for device in range(2):
                    with torch.cuda.device(device):
                        weight = torch.full((384, 5120), 0.015625,
                                            dtype=torch.bfloat16, device="cuda")
                        packed = nf12.encode(weight)
                        x = torch.full((256, 5120), 0.125, device="cuda")
                        nf12.linear_fp32(x, packed)
                        nf12_prefill_weights[device] = packed
                nf12_prefill_ready[0] = True
            if not hasattr(nf12_thread, "device"):
                nf12_thread.device = nf12_next_device[0] % 2
                nf12_next_device[0] += 1
        torch.cuda.set_device(nf12_thread.device)
        x = torch.full((256, 5120), 0.125, device="cuda")
        bias = torch.full((384,), 0.25, device="cuda")
        output = nf12.linear_fp32(x, nf12_prefill_weights[nf12_thread.device], bias)
        torch.cuda.current_stream().synchronize()
        if not bool(torch.all(output == 10.25)):
            raise AssertionError("concurrent NF12 prefill gate returned wrong values")
        return True

    cptc_lock = threading.Lock()
    cptc_thread = threading.local()
    cptc_state = {}
    cptc_next_device = 0

    def cptc_ops() -> bool:
        from gptqmodel.quantization.cptc import CPTCSpec, decode_weight, quantize_weight
        from gptqmodel.utils.cptc import native_ops

        nonlocal cptc_next_device
        spec = CPTCSpec()

        def pack(device):
            rng = torch.Generator().manual_seed(230)
            weight = torch.randn((16, 128), generator=rng)
            return quantize_weight(weight, spec, device=device)

        with cptc_lock:
            if not hasattr(cptc_thread, "device"):
                cptc_thread.device = torch.device("cuda", cptc_next_device % 2)
                cptc_next_device += 1
                cptc_thread.stream = torch.cuda.Stream(device=cptc_thread.device)
            device = cptc_thread.device
            torch.cuda.set_device(device)
            ops = native_ops(device)
            if ops is None:
                raise AssertionError("CPTC native extension is unavailable")
            if device not in cptc_state:
                cptc_state[device] = pack(device)

        with torch.cuda.stream(cptc_thread.stream):
            result = pack(device)
            expected = decode_weight(*result, spec, 128)
            args = (*(tensor.to(device) for tensor in result), spec.bits, spec.trellis_depth, spec.shift)
            decoded = ops.decode(*args, 128)
            x = torch.zeros((1, 128), dtype=torch.bfloat16, device=device)
            x[0, 0] = 1
            output = ops.mma(x, *args)
            decoded = decoded.cpu()
            output = output.cpu()
        cptc_thread.stream.synchronize()
        if not all(torch.equal(a, b) for a, b in zip(result, cptc_state[device])):
            raise AssertionError("concurrent CPTC encoder changed checkpoint bytes or scales")
        if not torch.equal(decoded, expected) or not torch.equal(output.flatten(), expected[:, 0]):
            raise AssertionError("concurrent CPTC decoder or MMA changed output")
        return True

    gpu_eigh_thread = threading.local()
    gpu_eigh_lock = threading.Lock()
    gpu_eigh_worker_count = 0

    def native_gpu_eigh() -> bool:
        from gptqmodel_torch.linalg._gpu_eigh import eigh, eigh_supported

        nonlocal gpu_eigh_worker_count
        if not hasattr(gpu_eigh_thread, "stream"):
            with gpu_eigh_lock:
                index = gpu_eigh_worker_count
                gpu_eigh_worker_count += 1
            gpu_eigh_thread.device = index % 2
            gpu_eigh_thread.seed = index
            gpu_eigh_thread.stream = torch.cuda.Stream(device=gpu_eigh_thread.device)

        device = gpu_eigh_thread.device
        torch.cuda.set_device(device)
        generator = torch.Generator().manual_seed(gpu_eigh_thread.seed)
        cases = (
            (8, 1, torch.float64),
            (16, 5, torch.float64),
            (48 if torch.version.hip else 22, 5, torch.float64),
            (2, 128, torch.float64),
            (33, 128, torch.float64),
            (2, 128, torch.float32),
        )
        for rows, batch, dtype in cases:
            samples = torch.randn(batch, rows, rows, generator=generator, dtype=torch.float64)
            matrix = (samples @ samples.mT).to(dtype)
            if batch == 1:
                matrix = matrix[0]
            else:
                matrix[0] = matrix[0].diagonal().diag()
            expected = torch.linalg.eigvalsh(matrix.double())

            with torch.cuda.stream(gpu_eigh_thread.stream):
                operand = matrix.to(device)
                if not eigh_supported(operand):
                    raise AssertionError("expected the native GPU eigensolver to accept the device")
                values, vectors = eigh(operand)
                actual_values = values.cpu()
                reconstruction = ((vectors * values.unsqueeze(-2)) @ vectors.mT).cpu()

            tolerance = 1e-11 if dtype == torch.float64 else 1e-5
            torch.testing.assert_close(
                actual_values, expected.to(actual_values.dtype), rtol=tolerance, atol=tolerance
            )
            torch.testing.assert_close(reconstruction, matrix, rtol=tolerance, atol=tolerance)
        if torch.version.hip:
            samples = torch.randn((4, 64, 8, 4), generator=generator)
            matrix = samples @ samples.mT
            expected = torch.linalg.eigvalsh(matrix.double())
            with torch.cuda.stream(gpu_eigh_thread.stream):
                operand = torch.empty((8, 128, 8, 16), device=device)[::2, ::2, :, ::2]
                operand.copy_(matrix)
                other = 1 - device
                with torch.cuda.device(other):
                    values, vectors = eigh(operand)
                    if torch.cuda.current_device() != other:
                        raise AssertionError("native eigh changed the worker's current device")
                values, vectors = values.cpu().double(), vectors.cpu().double()
            reconstruction = (vectors * values.unsqueeze(-2)) @ vectors.mT
            scale = matrix.norm(dim=(-1, -2))
            if ((reconstruction - matrix).norm(dim=(-1, -2)) > 2e-7 * scale).any():
                raise AssertionError("native rank-four eigh changed matrix reconstruction")
            if ((values - expected).norm(dim=-1) > 1e-7 * scale).any():
                raise AssertionError("native rank-four eigh changed eigenvalues")

        wide_rows, wide_batch = 2, 2048
        samples = torch.randn((1, wide_batch, wide_rows, wide_rows), generator=generator)
        matrix = samples @ samples.mT
        expected = torch.linalg.eigvalsh(matrix.double())
        with torch.cuda.stream(gpu_eigh_thread.stream):
            operand = torch.empty((2, wide_batch * 2, wide_rows, wide_rows * 2), device=device)[
                ::2, ::2, :, ::2
            ]
            operand.copy_(matrix)
            if not eigh_supported(operand):
                raise AssertionError("wide rank-four batch left the native envelope")
            other = 1 - device
            with torch.cuda.device(other):
                values, vectors = eigh(operand)
                if torch.cuda.current_device() != other:
                    raise AssertionError("native eigh changed the worker's current device")
            values, vectors = values.cpu().double(), vectors.cpu().double()
        reconstruction = (vectors * values.unsqueeze(-2)) @ vectors.mT
        scale = matrix.norm(dim=(-1, -2))
        if ((reconstruction - matrix).norm(dim=(-1, -2)) > 2e-7 * scale).any():
            raise AssertionError("native rank-four wide eigh changed matrix reconstruction")
        if ((values - expected).norm(dim=-1) > 1e-7 * scale).any():
            raise AssertionError("native rank-four wide eigh changed eigenvalues")

        if torch.version.hip:
            wide_rows, wide_batch = 17, 2048
            samples = torch.randn((1, wide_batch, wide_rows, wide_rows), generator=generator)
            matrix = samples @ samples.mT
            expected = torch.linalg.eigvalsh(matrix.double())
            with torch.cuda.stream(gpu_eigh_thread.stream):
                operand = matrix.to(device)
                if not eigh_supported(operand):
                    raise AssertionError("wide order-17 rank-four batch left the native envelope")
                values, vectors = eigh(operand)
                values, vectors = values.cpu().double(), vectors.cpu().double()
            reconstruction = (vectors * values.unsqueeze(-2)) @ vectors.mT
            scale = matrix.norm(dim=(-1, -2))
            if ((reconstruction - matrix).norm(dim=(-1, -2)) > 2e-6 * scale).any():
                raise AssertionError("native rank-four wide eigh changed matrix reconstruction")
            if ((values - expected).norm(dim=-1) > 1e-5 * scale).any():
                raise AssertionError("native rank-four wide eigh changed eigenvalues")
        if sys._is_gil_enabled():
            raise AssertionError("native eigh reenabled the GIL")
        return True

    triangular_lock = threading.Lock()
    triangular_thread = threading.local()
    triangular_next_worker = 0

    def gpu_triangular_solve() -> None:
        from gptqmodel_torch.linalg._gpu_bridge import supported_device
        from gptqmodel_torch.linalg._gpu_solve_triangular import solve_triangular, try_cptc_feedback

        nonlocal triangular_next_worker
        if not hasattr(triangular_thread, "index"):
            with triangular_lock:
                triangular_thread.index = triangular_next_worker
                triangular_next_worker += 1
            triangular_thread.device = torch.device("cuda", triangular_thread.index % 2)
            torch.cuda.set_device(triangular_thread.device)
            triangular_thread.stream = torch.cuda.Stream(device=triangular_thread.device)

        device = triangular_thread.device
        stream = triangular_thread.stream
        rows, width = 8, 512
        batch = width // rows
        scale = triangular_thread.index + 1
        with torch.cuda.stream(stream):
            dtype = torch.float32 if triangular_thread.index % 4 < 2 else torch.float64
            for order, columns in ((24, 257), (28, 65), (24, 1025)):
                sliced = torch.eye(order + 4, device=device, dtype=dtype)[2:-2, 2:-2].mT
                if device.index == 0:
                    storage = torch.full((columns, order + 5), scale, device=device, dtype=dtype)
                    matrix_rhs = storage[:, 2:order + 2].mT
                else:
                    storage = torch.full((order, columns + 5), scale, device=device, dtype=dtype)
                    matrix_rhs = storage[:, 2:columns + 2]
                matrix_output = solve_triangular(sliced, matrix_rhs)
                if not torch.equal(matrix_output, matrix_rhs):
                    raise AssertionError("CUDA/HIP triangular solve changed the padded RHS result")

            if not supported_device(sliced, kernel="solve_triangular"):
                return
            factor = torch.full((rows, rows), 0.125, dtype=torch.float64, device=device).triu(1)
            factor.diagonal().fill_(2)
            factor = factor.expand(batch, -1, -1)
            rhs_rows = (2 + torch.arange(rows - 1, -1, -1, dtype=torch.float64, device=device) / 8) * scale
            if device.index == 0:
                rhs = rhs_rows.expand(width, batch, rows).contiguous().permute(1, 2, 0)
            else:
                rhs = rhs_rows.reshape(1, rows, 1).expand(batch, rows, width).contiguous()
            output = solve_triangular(factor, rhs, upper=True)
            if not bool(torch.all(output == scale)):
                raise AssertionError("CUDA/HIP FP64 triangular solve changed the exact dyadic result")
            wide_width = 8192
            wide_batch = wide_width // rows
            wide_factor = factor[:1].expand(wide_batch, -1, -1)
            if device.index == 0:
                wide_rhs = rhs_rows.expand(wide_width, wide_batch, rows).contiguous().permute(1, 2, 0)
            else:
                wide_rhs = rhs_rows.reshape(1, rows, 1).expand(wide_batch, rows, wide_width).contiguous()
            wide_output = solve_triangular(wide_factor, wide_rhs, upper=True)
            if not bool(torch.all(wide_output == scale)):
                raise AssertionError("CUDA/HIP FP64 wide triangular solve changed the exact dyadic result")

            cholesky = torch.eye(width, dtype=torch.float64, device=device).mul_(2)
            cholesky[rows:, :rows].fill_(2 * scale)
            if device.index == 1:
                cholesky = cholesky.mT.contiguous().mT
            feedback = try_cptc_feedback(cholesky, rows)
            expected = torch.zeros((width, width), dtype=torch.float32, device=device)
            expected[rows:, :rows].fill_(scale)
            if feedback is None or not torch.equal(feedback, expected):
                raise AssertionError("Fused CPTC feedback changed the exact dyadic result")

    probes: Dict[str, Callable[[], Any]] = {
        "torch.cuda.is_available": torch.cuda.is_available,
        "torch.cuda.device_count": torch.cuda.device_count,
        "torch.cuda.get_device_name": lambda: torch.cuda.get_device_name(0),
        "torch.cuda.get_device_capability": lambda: torch.cuda.get_device_capability(0),
        "torch.cuda.get_device_properties": lambda: torch.cuda.get_device_properties(0).total_memory,
        "torch.cuda.current_device": torch.cuda.current_device,
        "gptqmodel.p2p.allocator_guard": p2p_allocator_guard,
        "torch.cuda.set_device": set_device_isolation,
        "gptqmodel_nfx.nf12.ops": nf12_ops,
        "CPTC native ops": cptc_ops,
        "CPTC private CPU pack storage": cptc_private_pack_storage,
        "CUDA/HIP FP64 triangular solve": gpu_triangular_solve,
        "gptqmodel_nf12_hip.embedding": nf12_hip_embedding,
        "MACaQ Triton W4A4": macaq_triton_w4a4,
        "MACaQ compiled flips ROCm": macaq_compiled_flips_rocm,
        "gptqmodel_nfx.nf12.gate": nf12_gate,
        "Tensor cache revision metadata": tensor_cache_revision,
        "CUDA/HIP Cholesky inverse out": cholesky_inverse_out,
        "Tensor.index_select row gather": embedding_row_gather,
        "Tensor.numpy strided visibility rows": strided_visibility_rows,
        "ADMM-Q eigensolve and rank update": admm_eigensolve_and_rank_update,
        "MagR eigensolve and grouped prox": magr_eigensolve_and_prox,
        "QuantEase coordinate sweep": quantease_coordinate_sweep,
        "SignRound autograd": signround_autograd,
        "DRQ refinement": drq_refinement,
        "DRQ capture row gather": drq_capture_rows,
        "Native GPU eigh": native_gpu_eigh,
        "Native CUDA/HIP LU": native_linalg_lu,
        "Native GPU SVD and pinv": native_gpu_svd_and_pinv,
        "GPT-QModel native vector norm": native_vector_norm,
        "AWQ FP32 dequantize_gemm": awq_fp32_dequantize,
        "AWQ tiled dequantize_gemm": awq_tiled_dequantize,
        "GPTQ native GPU Cholesky": gpu_cholesky,
        "GPTQ FP16 scale storage guard": gptq_scale_storage_guard,
        "GPTQ weight scale floor": gptq_weight_scale_floor,
        "Paro affine fit": paro_affine_fit,
        "VQRound vector codebook": vqround_codebook,
        "GPTVQ covariance inverse": gptvq_covariance_inverse,
        "VPTQ deterministic segment sum": vptq_segment_sum,
        "gptqmodel_nfx.nf12.prefill_gate": nf12_prefill_gate,
        "torch.cuda.current_stream": lambda: str(torch.cuda.current_stream()),
        "torch.cuda.Stream": lambda: str(torch.cuda.Stream()),
        "torch.cuda.stream (context manager)": lambda: str(torch.cuda.stream(torch.cuda.Stream())),
        "torch.cuda.Event": event_roundtrip,
        "Tensor.record_stream": record_stream_shared_tensor,
        "torch.cuda.synchronize": torch.cuda.synchronize,
        "torch.cuda.empty_cache": torch.cuda.empty_cache,
        "torch.cuda.mem_get_info": lambda: torch.cuda.mem_get_info(0)[0] >= 0,
        "torch.cuda.memory_allocated": torch.cuda.memory_allocated,
        "torch.cuda.max_memory_allocated": torch.cuda.max_memory_allocated,
        "torch.cuda.reset_peak_memory_stats": torch.cuda.reset_peak_memory_stats,
        "torch.cuda.memory_stats": lambda: len(torch.cuda.memory_stats()),
        "torch.cuda.set_per_process_memory_fraction": lambda: torch.cuda.set_per_process_memory_fraction(1.0),
        "torch.cuda.get_rng_state_all": lambda: len(torch.cuda.get_rng_state_all()),
        "torch.cuda.set_rng_state_all": rng_roundtrip,
        "torch.cuda.can_device_access_peer": lambda: bool(torch.cuda.can_device_access_peer(0, 1)),
        "torch.cuda.is_initialized": lambda: bool(torch.cuda.is_initialized()),
        "torch._C._cuda_hasPrimaryContext": lambda: bool(
            getattr(torch._C, "_cuda_hasPrimaryContext", lambda index: True)(0)
        ),
        "torch.cuda.is_current_stream_capturing": lambda: bool(torch.cuda.is_current_stream_capturing()),
        "torch.cuda.get_arch_list": lambda: len(torch.cuda.get_arch_list()),
        "torch.cuda.CUDAGraph + torch.cuda.graph": graph_capture,
        "torch.cuda.comm.broadcast_coalesced": broadcast_coalesced,
        "torch.cuda.comm.broadcast": comm_broadcast,
        "torch.cuda.comm.reduce_add": comm_reduce_add,
        "torch.cuda.comm.gather": comm_gather,
        "torch.cuda.comm.scatter": comm_scatter,
        "torch.empty": lambda: torch.empty(256, 256, device="cuda"),
        "torch.zeros": lambda: torch.zeros(256, 256, device="cuda"),
        "torch.ones": lambda: torch.ones(256, 256, device="cuda"),
        "torch.full": lambda: torch.full((256, 256), 3.0, device="cuda"),
        "torch.randn": t,
        "torch.rand": lambda: torch.rand(256, 256, device="cuda"),
        "torch.arange": lambda: torch.arange(4096, device="cuda"),
        "torch.eye": lambda: torch.eye(256, device="cuda"),
        "torch.tensor": lambda: torch.tensor([1.0, 2.0, 3.0], device="cuda"),
        "torch.as_tensor": lambda: torch.as_tensor([1.0, 2.0], device="cuda"),
        "torch.as_tensor (__cuda_array_interface__ view)": cuda_array_interface_view,
        "torch.from_numpy": lambda: torch.from_numpy(__import__("numpy").arange(16)),
        "torch.zeros_like": lambda: torch.zeros_like(t(64)),
        "torch.ones_like": lambda: torch.ones_like(t(64)),
        "torch.empty_like": lambda: torch.empty_like(t(64)),
        "torch.full_like": lambda: torch.full_like(t(64), 2.0),
        "torch.cat": lambda: torch.cat([t(64), t(64)], dim=0),
        "torch.stack": lambda: torch.stack([t(64), t(64)]),
        "torch.split": lambda: torch.split(t(64), 32),
        "torch.unsqueeze": lambda: torch.unsqueeze(t(64), 0),
        "torch.diagonal": lambda: torch.diagonal(t(64)),
        "torch.matmul": lambda: torch.matmul(t(256), t(256)),
        "torch.einsum": lambda: torch.einsum("ij,jk->ik", t(128), t(128)),
        "torch.where": lambda: torch.where(t(128) > 0, t(128), t(128)),
        "torch.maximum": lambda: torch.maximum(t(128), t(128)),
        "torch.clamp": lambda: torch.clamp(t(128), -1.0, 1.0),
        "torch.round": lambda: torch.round(t(128)),
        "torch.rsqrt": lambda: torch.rsqrt(t(128).abs() + 1.0),
        "torch.topk": lambda: torch.topk(t(128).flatten(), 8),
        "torch.argsort": lambda: torch.argsort(t(128).flatten()),
        "torch.sum": lambda: torch.sum(t(128)),
        "torch.mean": lambda: torch.mean(t(128)),
        "torch.all": lambda: torch.all(t(128) > -100.0),
        "torch.equal": lambda: torch.equal(t(64), t(64)),
        "torch.isfinite": lambda: torch.isfinite(t(128)),
        "torch.isnan": lambda: torch.isnan(t(128)),
        "torch.bitwise_and": lambda: torch.bitwise_and(torch.arange(1024, device="cuda"), torch.arange(1024, device="cuda")),
        "torch.bitwise_or": lambda: torch.bitwise_or(torch.arange(1024, device="cuda"), torch.arange(1024, device="cuda")),
        "torch.bitwise_xor": lambda: torch.bitwise_xor(torch.arange(1024, device="cuda"), torch.arange(1024, device="cuda")),
        "torch.bitwise_left_shift + torch.bitwise_right_shift": turboquant_bitpack,
        "Tensor.view(dtype) FP32 exponent": fp32_exponent_view,
        "torch.bucketize": turboquant_bucketize,
        "torch.cumulative_trapezoid + torch.trapezoid": turboquant_trapezoid,
        "torch.searchsorted": turboquant_searchsorted,
        "TurboQuant Hadamard butterfly": turboquant_hadamard,
        "TurboQuant codebook solver": turboquant_codebook,
        "TurboQuant packed cache": turboquant_cache,
        "torch.floor_divide": lambda: torch.floor_divide(torch.arange(1024, device="cuda:0"), 7),
        "torch.abs": lambda: torch.abs(t(128)),
        "torch.exp": lambda: torch.exp(t(128) * 0.01),
        "torch.log": lambda: torch.log(t(128).abs() + 1.0),
        "torch.pow": lambda: torch.pow(t(128).abs() + 1.0, 2.0),
        "Tensor.to (cuda:0 -> cuda:1)": cross_device_to,
        "Tensor.copy_ (cuda:0 -> cuda:1, non_blocking)": cross_device_copy,
        "torch.save + torch.load": save_load,
        "torch.Generator(device='cuda')": generator_roundtrip,
        "torch.inference_mode": lambda: _no_grad_result(torch, torch.inference_mode),
        "torch.no_grad": lambda: _no_grad_result(torch, torch.no_grad),
        "torch.is_autocast_enabled + torch.autocast (CPU)": cpu_autocast_override,
        "torch.is_autocast_enabled + torch.autocast (CUDA)": cuda_autocast_disable,
        "torch.get_autocast_dtype + torch.autocast (CUDA)": cuda_autocast_dtype,
        "torch.set_num_threads (per worker)": set_num_threads_thread_local,
        "Native CUDA/HIP QR": native_qr,
    }
    return probes


def _no_grad_result(torch: Any, context: Callable[[], Any]) -> bool:
    with context():
        out = torch.ones(64, device="cuda") * 2
    return not out.requires_grad


# Probes that touch CUDA unconditionally, whatever their arguments. On a
# CPU-only host they must SKIP: the ledger records thread-safety of an API, not
# whether the machine has a GPU, and an ERROR row there reads as a real
# regression (#6319).
_REQUIRES_GPU_PROBES = frozenset({
    "Tensor.index_select row gather",
    "torch.bucketize",
    "torch.bitwise_left_shift + torch.bitwise_right_shift",
    "torch.cumulative_trapezoid + torch.trapezoid",
    "torch.searchsorted",
    "TurboQuant Hadamard butterfly",
})


def _requires_two_gpus(name: str) -> bool:
    return (".comm." in name or "cuda:0 -> cuda:1" in name
            or name.endswith("can_device_access_peer") or name.startswith("gptqmodel_nfx.nf12.")
            or name in (
                "gptqmodel_nf12_hip.embedding",
                "CPTC native ops",
                "CUDA/HIP FP64 triangular solve",
                "MACaQ Triton W4A4",
                "MACaQ compiled flips ROCm",
                "ADMM-Q eigensolve and rank update",
                "MagR eigensolve and grouped prox",
                "QuantEase coordinate sweep",
                "SignRound autograd",
                "DRQ refinement",
                "DRQ capture row gather",
                "Native GPU eigh",
                "Native CUDA/HIP LU",
                "Native GPU SVD and pinv",
                "GPT-QModel native vector norm",
                "AWQ FP32 dequantize_gemm",
                "AWQ tiled dequantize_gemm",
                "GPTQ native GPU Cholesky",
                "GPTQ FP16 scale storage guard",
                "GPTQ weight scale floor",
                "Paro affine fit",
                "VQRound vector codebook",
                "GPTVQ covariance inverse",
                "VPTQ deterministic segment sum",
                "Native CUDA/HIP QR",
                "Tensor.record_stream",
                "Tensor.view(dtype) FP32 exponent",
                "Tensor.numpy strided visibility rows",
            ))


def run_child(name: str) -> int:
    import torch

    probes = build_probes()
    fn = probes[name]
    if _requires_two_gpus(name) and _gpu_count() < 2:
        print(json.dumps({"status": "SKIP", "detail": "needs >= 2 GPUs"}))
        return 0
    if name == "CUDA/HIP Cholesky inverse out" and len(_cholesky_inverse_devices(torch)) < 2:
        print(json.dumps({"status": "SKIP", "detail": "needs two supported Cholesky inverse GPUs (RTX 4090, RTX 5090, or R9700)"}))
        return 0
    if name in _REQUIRES_GPU_PROBES and _gpu_count() < 1:
        print(json.dumps({"status": "SKIP", "detail": "needs >= 1 GPU"}))
        return 0
    if name.startswith("gptqmodel_nfx.nf12.") and torch.version.hip is not None:
        print(json.dumps({"status": "SKIP", "detail": "native NF12 operator is NVIDIA-only"}))
        return 0
    if name == "gptqmodel_nf12_hip.embedding" and torch.version.hip is None:
        print(json.dumps({"status": "SKIP", "detail": "native HIP NF12 embedding is AMD-only"}))
        return 0
    if name == "MACaQ compiled flips ROCm" and torch.version.hip is None:
        print(json.dumps({"status": "SKIP", "detail": "ROCm compiled flip probe is AMD-only"}))
        return 0
    if name == "Native GPU SVD and pinv":
        from gptqmodel_torch.linalg._gpu_bridge import supported_device

        if not all(supported_device(torch.empty(0, device=f"cuda:{index}"), kernel="svd") for index in (0, 1)):
            print(json.dumps({"status": "SKIP", "detail": "needs two RTX 4090, RTX 5090, or Radeon AI PRO R9700 GPUs"}))
            return 0
    if name in {
        "ADMM-Q eigensolve and rank update",
        "MagR eigensolve and grouped prox",
        "QuantEase coordinate sweep",
        "SignRound autograd",
        "DRQ refinement",
        "DRQ capture row gather",
        "Native GPU eigh",
        "CUDA/HIP Cholesky inverse out",
        "VQRound vector codebook",
        "GPTVQ covariance inverse",
        "VPTQ deterministic segment sum",
        "CUDA/HIP FP64 triangular solve",
        "Native CUDA/HIP LU",
        "Native GPU SVD and pinv",
        "GPT-QModel native vector norm",
        "Native CUDA/HIP QR",
        "Tensor.record_stream",
        "Tensor.view(dtype) FP32 exponent",
        "Tensor.numpy strided visibility rows",
    } and getattr(
        sys, "_is_gil_enabled", lambda: True
    )():
        print(json.dumps({"status": "SKIP", "detail": "needs PYTHON_GIL=0"}))
        return 0
    try:
        if name in {"QuantEase coordinate sweep", "SignRound autograd"}:
            torch.cuda.init()
        if name == "Native GPU eigh":
            from gptqmodel_torch.linalg._gpu_bridge import load_kernel, supported_device

            devices = [torch.device("cuda", index) for index in range(2)]
            if not all(supported_device(torch.empty((), device=device), kernel="eigh") for device in devices):
                print(json.dumps({"status": "SKIP", "detail": "needs two RTX 4090, RTX 5090, or R9700 GPUs"}))
                return 0
            for device in devices:
                load_kernel("eigh", device)
        if name == "GPT-QModel native vector norm":
            from gptqmodel_torch.linalg._gpu_bridge import load_kernel, supported_device

            devices = [torch.device("cuda", index) for index in range(2)]
            if not all(supported_device(torch.empty(0, device=device), kernel="vector_norm") for device in devices):
                print(json.dumps({"status": "SKIP", "detail": "needs two RTX 4090, RTX 5090, or R9700 GPUs"}))
                return 0
            for device in devices:
                load_kernel("vector_norm", device)
        if name == "Native CUDA/HIP QR":
            from gptqmodel_torch.linalg._gpu_bridge import load_kernel, supported_device

            devices = [torch.device("cuda", index) for index in range(2)]
            if not all(supported_device(torch.empty(0, device=device), kernel="qr") for device in devices):
                print(json.dumps({"status": "SKIP", "detail": "needs two RTX 4090, RTX 5090, or R9700 GPUs"}))
                return 0
            for device in devices:
                load_kernel("qr", device)
        if name == "Native CUDA/HIP LU":
            from gptqmodel_torch.linalg._gpu_bridge import load_kernel, supported_device

            devices = [torch.device("cuda", index) for index in range(2)]
            if not all(supported_device(torch.empty(0, device=device), kernel="lu") for device in devices):
                print(json.dumps({"status": "SKIP", "detail": "needs two RTX 4090, RTX 5090, or R9700 GPUs"}))
                return 0
            for device in devices:
                load_kernel("lu", device)
        if name in SINGLE_SHOT:
            fn()
        else:
            with ThreadPoolExecutor(max_workers=THREADS) as pool:
                list(pool.map(lambda index: fn(), range(THREADS * ITERS)))
    except Exception as exc:  # noqa: BLE001 - report, never re-raise
        print(json.dumps({"status": "ERROR", "detail": f"{type(exc).__name__}: {exc}"}))
        return 0
    print(json.dumps({"status": "PASS"}))
    return 0


def run_probe(name: str) -> Dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = REPO_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        completed = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--child", name],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SECONDS,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"status": "HANG", "detail": f"no result within {PROBE_TIMEOUT_SECONDS}s"}
    if completed.returncode != 0:
        tail = [line for line in (completed.stderr or completed.stdout or "").splitlines() if line][-3:]
        return {"status": "CRASH", "detail": f"exit {completed.returncode}: {' | '.join(tail)}"}
    for line in reversed((completed.stdout or "").splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return {"status": "ERROR", "detail": "probe produced no JSON result"}


def environment() -> Dict[str, Any]:
    import torch

    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    gil_enabled = getattr(sys, "_is_gil_enabled", lambda: True)()
    return {
        "python": sys.version.split()[0],
        "free_threaded": hasattr(sys, "_is_gil_enabled"),
        "gil_enabled": gil_enabled,
        "torch": torch.__version__,
        "backend": "ROCm" if getattr(torch.version, "hip", None) else "CUDA",
        "gpus": gpus,
        "platform": platform.platform(),
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--all", action="store_true", help="probe every API (default)")
    parser.add_argument("--only", action="append", default=[], help="probe one API by name")
    parser.add_argument("--json", default="", help="write/read the results file")
    args = parser.parse_args(argv)

    if args.child:
        return run_child(args.child)

    names = args.only or list(build_probes())
    results: Dict[str, Any] = {}
    for index, name in enumerate(names, start=1):
        result = run_probe(name)
        results[name] = result
        print(f"[{index}/{len(names)}] {name}: {result['status']}", file=sys.stderr)

    payload = {"env": environment(), "results": results}
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
