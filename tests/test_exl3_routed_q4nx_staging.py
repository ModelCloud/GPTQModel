# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Routed Q4NX staging bounds and dispatch parity.

``routed_q4nx`` chunks the native ``exl3_moe_coop`` launch by ``256 // topk``
rows.  Before this change it prescaled the whole batch into one FP16 plane and
collected one FP32 output per chunk before ``torch.cat``, doubling the output
plane at peak.  These tests pin the peak, the chunk-boundary numerics against
an independent FP64 Torch oracle, and CUDA Graph capture/replay.
"""

import gc
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from gptqmodel.models.ports.deepseek_v41_flash.exl3 import V41Q4NXLinear, routed_q4nx
from tests.test_exllamav3_torch_padding import _oracle_weight


pytestmark = pytest.mark.skipif(
    torch.version.hip is not None or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() < (8, 0),
    reason="requires NVIDIA SM80 or newer",
)

MIB = 1024 * 1024


class _Layer(torch.nn.Module):
    def __init__(
        self, width, intermediate, experts, device, *,
        seed=7, scales=None, oracle=False,
    ):
        super().__init__()
        generator = torch.Generator(device=device).manual_seed(seed)
        suh_scale, svh_scale = scales if scales is not None else (0.2, 0.2)
        self.dense = []
        self.experts = torch.nn.ModuleList()
        for _ in range(experts):
            expert = torch.nn.Module()
            weights = []
            for name, k, n in (
                ("gate", width, intermediate),
                ("up", width, intermediate),
                ("down", intermediate, width),
            ):
                trellis = torch.randint(
                    -32768, 32768, (k // 16, n // 16, 56),
                    dtype=torch.int16, device=device, generator=generator,
                )
                suh = torch.full((k,), suh_scale, dtype=torch.float16, device=device)
                svh = torch.full((n,), svh_scale, dtype=torch.float16, device=device)
                setattr(
                    expert, name,
                    V41Q4NXLinear.from_tensors(
                        in_features=k, out_features=n, name=name,
                        tensors={
                            "trellis": trellis, "suh": suh, "svh": svh,
                            "q4nx": torch.ones((), dtype=torch.int32, device=device),
                        },
                    ),
                )
                if oracle:
                    packed = {
                        "trellis": trellis.cpu(),
                        "suh": suh.cpu(),
                        "svh": svh.cpu(),
                        "q4nx": True,
                    }
                    weights.append(_oracle_weight(packed, device=device))
            expert.limit = 10.0
            self.experts.append(expert)
            if oracle:
                self.dense.append(tuple(weights))
        self.router = SimpleNamespace(scale=1.0, normalize=True)
        self._q4nx_exact_decode = False
        self._q4nx_tables = None


def _routing(tokens, experts, topk, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    scores = torch.rand(tokens, experts, device=device, generator=generator)
    indices = scores.sort(dim=1, stable=True).indices[:, :topk].contiguous()
    weights = torch.rand(tokens, topk, device=device, generator=generator) + 0.1
    weights = (weights / weights.sum(1, keepdim=True)).contiguous()
    return indices, weights


def _fp64_reference(layer, x, indices, weights):
    tokens, width = x.shape
    result = torch.zeros((tokens, width), dtype=torch.float32, device=x.device)
    values = x.double()
    for expert, (gate, up, down) in enumerate(layer.dense):
        rows, slots = torch.where(indices == expert)
        if rows.numel() == 0:
            continue
        limit = layer.experts[expert].limit
        g = (values[rows] @ gate.double()).bfloat16().float().clamp(max=limit)
        u = (values[rows] @ up.double()).bfloat16().float().clamp(-limit, limit)
        activation = (
            F.silu(g) * u * weights[rows, slots, None]
        ).bfloat16()
        contribution = (activation.double() @ down.double()).bfloat16().float()
        result.index_add_(0, rows, contribution)
    return result


def _peak_mib(fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del out
    return peak


def test_routed_q4nx_chunked_staging_bounds_scratch():
    device = torch.device("cuda", torch.cuda.current_device())
    width, intermediate, experts, tokens, topk = 2048, 1024, 8, 4096, 8
    layer = _Layer(width, intermediate, experts, device, seed=7)
    generator = torch.Generator(device=device).manual_seed(11)
    x = (torch.randn(tokens, width, device=device, generator=generator) * 0.1).bfloat16()
    indices, weights = _routing(tokens, experts, topk, device, seed=11)

    def run():
        return routed_q4nx(layer, x, indices, weights)

    first = run()
    second = run()
    assert torch.equal(first, second)
    assert first.shape == (tokens, width) and first.dtype == torch.float32
    del first, second

    peak = _peak_mib(run)
    assert peak < 60.0, (
        f"routed Q4NX staging retained {peak:.1f} MiB; the chunked staging "
        "keeps the output plus one 256-slot chunk under the 60 MiB bound"
    )


@pytest.fixture(scope="module")
def oracle_layer():
    device = torch.device("cuda", torch.cuda.current_device())
    return _Layer(128, 128, 8, device, seed=5, scales=(0.2, 0.2), oracle=True)


@pytest.fixture(scope="module")
def oracle_layer16():
    device = torch.device("cuda", torch.cuda.current_device())
    return _Layer(128, 128, 16, device, seed=13, scales=(0.2, 0.2), oracle=True)


@pytest.mark.parametrize(
    "topk,tokens",
    [
        (2, 1),
        (2, 127),
        (2, 129),
        (3, 1),
        (3, 84),
        (3, 86),
        (8, 1),
        (8, 31),
        (8, 33),
        (8, 70),
    ],
)
def test_routed_q4nx_chunked_staging_matches_fp64_oracle(oracle_layer, topk, tokens):
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(17 + topk * 100 + tokens)
    x = (torch.randn(tokens, 128, device=device, generator=generator) * 1.5).bfloat16()
    indices, weights = _routing(tokens, 8, topk, device, seed=23 + tokens)
    actual = routed_q4nx(oracle_layer, x, indices, weights)
    expected = _fp64_reference(oracle_layer, x, indices, weights)
    torch.testing.assert_close(actual, expected, rtol=5e-3, atol=2e-3)
    assert (actual - expected).norm() <= 5e-3 * expected.norm()


@pytest.mark.parametrize("tokens", [1, 15, 17])
def test_routed_q4nx_chunked_staging_topk16_matches_fp64_oracle(oracle_layer16, tokens):
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(71 + tokens)
    x = (torch.randn(tokens, 128, device=device, generator=generator) * 1.5).bfloat16()
    indices, weights = _routing(tokens, 16, 16, device, seed=79 + tokens)
    actual = routed_q4nx(oracle_layer16, x, indices, weights)
    expected = _fp64_reference(oracle_layer16, x, indices, weights)
    torch.testing.assert_close(actual, expected, rtol=5e-3, atol=2e-3)
    assert (actual - expected).norm() <= 5e-3 * expected.norm()


def test_routed_q4nx_chunked_output_is_bitwise_chunk_concat(oracle_layer):
    device = torch.device("cuda", torch.cuda.current_device())
    tokens, topk = 70, 8
    generator = torch.Generator(device=device).manual_seed(41)
    x = (torch.randn(tokens, 128, device=device, generator=generator) * 0.5).bfloat16()
    indices, weights = _routing(tokens, 8, topk, device, seed=43)
    full = routed_q4nx(oracle_layer, x, indices, weights)
    chunk = 256 // topk
    pieces = [
        routed_q4nx(
            oracle_layer, x[start:min(start + chunk, tokens)],
            indices[start:min(start + chunk, tokens)],
            weights[start:min(start + chunk, tokens)],
        )
        for start in range(0, tokens, chunk)
    ]
    assert torch.equal(full, torch.cat(pieces))

    # Non-contiguous input is packed per chunk without changing the result.
    strided = torch.empty((tokens, 128 * 2), dtype=x.dtype, device=device)
    strided[:, ::2] = x
    strided_view = strided[:, ::2]
    assert not strided_view.is_contiguous()
    assert torch.equal(
        routed_q4nx(oracle_layer, strided_view, indices, weights), full,
    )


def test_routed_q4nx_chunked_staging_cuda_graph(oracle_layer):
    device = torch.device("cuda", torch.cuda.current_device())
    tokens, topk = 70, 8
    generator = torch.Generator(device=device).manual_seed(53)
    x = (torch.randn(tokens, 128, device=device, generator=generator) * 0.5).bfloat16()
    indices, weights = _routing(tokens, 8, topk, device, seed=59)
    with torch.inference_mode():
        eager = routed_q4nx(oracle_layer, x, indices, weights)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            routed_q4nx(oracle_layer, x, indices, weights)
            with torch.cuda.graph(graph, stream=stream):
                captured = routed_q4nx(oracle_layer, x, indices, weights)
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
        assert torch.equal(captured, eager)

        x.mul_(-1.0)
        graph.replay()
        changed = routed_q4nx(oracle_layer, x, indices, weights)
        assert torch.equal(captured, changed)
        assert not torch.equal(captured, eager)
