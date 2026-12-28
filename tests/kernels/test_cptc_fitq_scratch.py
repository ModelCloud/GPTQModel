# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound CPTC and FITQ encoder scratch without changing their outputs."""

import sys
import threading
import time

import pytest
import torch

from gptqmodel.quantization import fitq_codec as codec
from gptqmodel.utils import cptc_cpu
from gptqmodel.utils.cptc import native_ops as cptc_native_ops
from gptqmodel.utils.fitq import native_ops as fitq_native_ops


def _cuda_peak_delta(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    return result, torch.cuda.max_memory_allocated() - base


def test_fitq_native_encoder_bounds_backptr_scratch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device required")
    ops = fitq_native_ops(torch.device("cuda", 0))
    if ops is None:
        pytest.skip("FITQ native kernels unavailable on this device")

    code = codec.get_code("t4")
    keep = 1024
    per_parent = max(1, min(16, 4096 // keep))
    generator = torch.Generator(device="cuda").manual_seed(7)
    targets = torch.randn(512, 256, device="cuda", generator=generator)

    def encode(targets):
        return ops.encode(
            targets, code.L, code.trellis_kS, 1, code.sc, code.delta,
            code.f_bits, keep, per_parent, 16,
        )

    warm_words, warm_q = encode(targets)
    del warm_words, warm_q
    torch.cuda.synchronize()

    (words, q), peak = _cuda_peak_delta(lambda: encode(targets))
    # The old allocation held one 32-bit backpointer for every 512*64*1024
    # candidate: 128 MiB. Chunking caps the backpointer at 64 MiB.
    assert peak < 96 << 20, f"FITQ encoder scratch {peak / 2**20:.1f} MiB exceeds bound"

    left = encode(targets[:256])
    right = encode(targets[256:])
    assert torch.equal(words, torch.cat((left[0], right[0])))
    assert torch.equal(q, torch.cat((left[1], right[1])))


def test_cptc_native_encoder_bounds_block_scratch():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/ROCm device required")
    ops = cptc_native_ops(torch.device("cuda", 0))
    if ops is None:
        pytest.skip("CPTC native kernels unavailable on this device")

    bits = 4
    blocks = 512
    length = 128
    generator = torch.Generator(device="cuda").manual_seed(11)
    decoded = torch.randn(1 << 16, device="cuda", generator=generator).half()
    table = ops.prepare_encode_table(decoded, bits)
    targets = torch.randn(blocks, length, device="cuda", generator=generator)

    warm = ops.encode(targets, table, bits)
    del warm
    torch.cuda.synchronize()

    path, peak = _cuda_peak_delta(lambda: ops.encode(targets, table, bits))
    # One byte of backpointer per block x step x prefix: 512*128*4096 = 256 MiB
    # before chunking, 128 MiB with 256-block chunks.
    assert peak < 192 << 20, f"CPTC encoder scratch {peak / 2**20:.1f} MiB exceeds bound"

    left = ops.encode(targets[:256], table, bits)
    right = ops.encode(targets[256:], table, bits)
    assert torch.equal(path, torch.cat((left, right)))


def _rss_bytes():
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


def test_cptc_cpu_encoder_bounds_row_scratch():
    if not sys.platform.startswith("linux"):
        pytest.skip("RSS sampling requires Linux /proc")
    ops = cptc_cpu.cpu_ops()
    if ops is None:
        pytest.skip("CPTC CPU encoder cannot be built here")

    rows, length, bits, depth = 192, 128, 1, 16
    generator = torch.Generator().manual_seed(17)
    blocks = torch.randn(rows, length, generator=generator)
    decoded = torch.randn(1 << depth, generator=generator)

    peak = [0]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], _rss_bytes())
            time.sleep(0.001)

    baseline = _rss_bytes()
    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        path = ops.encode(blocks, decoded, bits)
    finally:
        stop.set()
        sampler.join(timeout=1)
    # Without row chunking this call keeps 768 MiB of row scratch; the 256 MiB
    # budget holds the live peak under 384 MiB.
    assert peak[0] - baseline < 384 << 20, f"CPTC CPU scratch {(peak[0] - baseline) / 2**20:.1f} MiB exceeds bound"

    expected = torch.cat(
        [ops.encode(blocks[start:start + 64], decoded, bits) for start in range(0, rows, 64)]
    )
    assert torch.equal(path, expected)
