# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BF16 inference coverage for GPTQModel's lightweight NF12 API.

The expected values come from dense Torch BF16 weights, independently of the
NF12 decoder and the native inference operators.
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from gptqmodel_nfx import nf12
from tests.accelerator_gates import nf12_skip_reason, requires_nvidia_cuda
from tests.nf12_embedding_cases import (
    OBSERVED_LITE_PREFILL_CASES,
    assert_embedding_lookup_exact,
    observed_lite_prefill_case,
    small_embedding_case,
)


def _cuda():
    reason = nf12_skip_reason()
    if reason:
        pytest.skip(reason)
    return torch.device("cuda:0")


def test_native_runtime_stays_testable_without_build_tools(monkeypatch):
    device = _cuda()
    monkeypatch.setattr(shutil, "which", lambda name: None)

    assert nf12_skip_reason() is None
    weight = torch.ones((16, 64), device=device, dtype=torch.bfloat16)
    x = torch.ones((2, 64), device=device, dtype=torch.bfloat16)
    packed = nf12.encode(weight)
    actual = nf12.linear(x, packed)
    assert actual.dtype == x.dtype
    assert torch.equal(actual, torch.full((2, 16), 64, device=device, dtype=x.dtype))


_FP32_DECODE_EDGE_BITS = (
    0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x7F7F, 0xFF7F,
    0x7F80, 0xFF80, 0x7FC0, 0x7FFF, 0x7F81, 0x0002, 0x0080, 0x8080,
)


@pytest.mark.parametrize("shape", [(16, 64), (32, 128), (256, 512)])
def test_native_decode_fp32_is_bit_identical_to_decode_then_widen(shape):
    device = _cuda()
    n, k = shape
    generator = torch.Generator(device=device).manual_seed(9100 + n + k)
    dense = (torch.randn(shape, generator=generator, device=device) * 0.02).bfloat16()
    edge = torch.tensor(_FP32_DECODE_EDGE_BITS, dtype=torch.uint16).view(torch.int16)
    dense.view(torch.int16)[0, : edge.numel()] = edge.to(device)
    dense.view(torch.int16)[1, : edge.numel()] = edge.flip(0).to(device)
    packed = nf12.encode(dense)

    fused = nf12.decode_fp32(packed)
    widened = nf12.decode(packed).float()

    assert fused.dtype == torch.float32
    assert tuple(fused.shape) == shape
    # Widening is exact, so the two routes must agree bit for bit, including
    # signed zero, subnormals, infinities and NaN payloads.
    assert torch.equal(fused.view(torch.int32), widened.view(torch.int32))
    assert bool(torch.signbit(fused[0, 1]))
    assert bool(torch.isinf(fused[0, 8]))
    assert bool(torch.isnan(fused[0, 10]))
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}


@pytest.mark.parametrize("shape", [
    (16, 64), (32, 5120), (128, 512), (128, 5120), (384, 5120), (512, 5120),
])
def test_native_linear_and_exact_weight_roundtrip(shape):
    device = _cuda()
    n, k = shape
    generator = torch.Generator(device=device).manual_seed(540 + n + k)
    weight = (torch.randn(shape, generator=generator, device=device) * 0.02).bfloat16()
    # A signed zero is part of the weight format's exactness contract.
    weight[0, 0] = -0.0
    x = (torch.randn((3, k), generator=generator, device=device) * 0.05).bfloat16()
    bias = (torch.randn((n,), generator=generator, device=device) * 0.01).bfloat16()

    packed = nf12.encode(weight)
    restored = nf12.decode(packed)
    assert torch.equal(restored.view(torch.int16), weight.view(torch.int16))
    assert packed.packed.nbytes == weight.nbytes * 3 // 4

    actual = nf12.linear(x, packed, bias)
    oracle_fp32 = F.linear(x.float(), weight.float(), bias.float())
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), oracle_fp32, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(actual, oracle_fp32.bfloat16(), rtol=2e-3, atol=2e-3)
    module = nf12.NF12Linear.from_weight(packed, bias)
    assert torch.equal(module(x), actual)
    if n >= 32:
        sliced = packed.narrow_rows(16, 16)
        assert torch.equal(nf12.decode(sliced).view(torch.int16),
                           weight[16:32].contiguous().view(torch.int16))


def test_native_embedding_preserves_row_bits_and_shape():
    device = _cuda()
    weight, ids = small_embedding_case(device)
    packed = nf12.encode(weight)
    actual = assert_embedding_lookup_exact(lambda values: nf12.embedding(values, packed), weight, ids)
    assert torch.equal(nf12.NF12Embedding.from_weight(packed)(ids), actual)


def test_repeat4_uses_single_copy_from_preloaded_legacy_namespace(monkeypatch):
    from gptqmodel_nfx.nf12 import _library, api

    bits = torch.tensor([[-32768, 0x7FC1, 1, -1], [0, 1, 2, 3]], dtype=torch.int16)
    single = bits.view(torch.bfloat16).reshape(2, 1, 4)
    legacy = SimpleNamespace(**{name: lambda *args: None for name in (
        "encode", "decode", "linear", "encode_moe", "moe_linear", "_fused_moe")})
    legacy.embedding = lambda *args: single
    monkeypatch.setattr(torch.ops, "nf12", legacy)
    monkeypatch.setattr(torch.version, "hip", None)
    loaded = threading.Event()
    monkeypatch.setattr(_library, "_loaded", loaded)
    monkeypatch.setattr(api, "_check_cuda", lambda *_: None)
    ids = torch.tensor([[0], [-1]], dtype=torch.int64)
    weight = SimpleNamespace(packed=torch.empty((16, 96), dtype=torch.uint8),
                             escapes=torch.empty((0, 8), dtype=torch.int16), exp_base=0)

    actual = api.embedding_repeat4(ids, weight)

    assert loaded.is_set()
    assert actual.shape == (2, 1, 4, 4)
    assert torch.equal(actual.view(torch.int16),
                       single.unsqueeze(-2).repeat(1, 1, 4, 1).view(torch.int16))


@pytest.mark.skipif(
    not requires_nvidia_cuda(), reason="the native NF12 loader is NVIDIA CUDA only"
)
def test_preloaded_partial_namespace_is_reused_without_a_second_load(monkeypatch):
    """A legacy namespace must not trigger a JIT/load attempt (#3886)."""
    from gptqmodel_nfx.nf12 import _library

    legacy = SimpleNamespace(embedding=lambda *args: None, decode=lambda *args: None)
    monkeypatch.setattr(torch.ops, "nf12", legacy)
    monkeypatch.setattr(_library, "_loaded", threading.Event())

    def _unexpected_build(*args, **kwargs):
        raise AssertionError("a preloaded namespace must not start a build")

    monkeypatch.setattr(_library, "library_path", _unexpected_build)

    assert _library.has_ops("embedding")
    assert not _library.has_ops("embedding", "rowmajor_pack")
    assert not _library._registered()

    _library.load()

    assert _library._loaded.is_set()
    assert _library.has_ops("embedding", "decode")


@pytest.mark.skipif(
    not requires_nvidia_cuda(), reason="the native NF12 loader is NVIDIA CUDA only"
)
def test_require_reports_only_the_missing_operator(monkeypatch):
    from gptqmodel_nfx.nf12 import _library

    legacy = SimpleNamespace(embedding=lambda *args: None)
    monkeypatch.setattr(torch.ops, "nf12", legacy)
    monkeypatch.setattr(_library, "_loaded", threading.Event())

    _library.require("embedding")
    assert _library._loaded.is_set()

    with pytest.raises(RuntimeError, match="rowmajor_pack"):
        _library.require("embedding", "rowmajor_pack")


@pytest.mark.parametrize("m,id_dtype", [(6, torch.int32), (312, torch.int64),
                                          (1536, torch.int64), (3072, torch.int64)])
def test_native_embedding_repeat4_matches_dense_torch_and_keeps_packed_weight(m, id_dtype):
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(14100 + m)
    weight = torch.randn((512, 5120), generator=generator, device=device).bfloat16()
    weight[0, 0] = -0.0
    weight[0, 1] = 2.0**-20
    ids = torch.randint(weight.shape[0], (m,), generator=generator, device=device, dtype=id_dtype)
    ids[0] = 0
    ids[-1] = weight.shape[0] - 1
    packed = nf12.encode(weight)
    expected = F.embedding(ids, weight).unsqueeze(1).repeat(1, 4, 1)
    for _ in range(2):
        actual = nf12.embedding_repeat4(ids, packed)
        assert actual.shape == (m, 4, 5120)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    invalid = ids.clone()
    invalid[0], invalid[-1] = -1, weight.shape[0]
    result = nf12.embedding_repeat4(invalid, packed)
    assert torch.count_nonzero(result[0].view(torch.int16)) == 0
    assert torch.count_nonzero(result[-1].view(torch.int16)) == 0
    assert torch.equal(result[1:-1].view(torch.int16), expected[1:-1].view(torch.int16))
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}


@pytest.mark.parametrize("m,id_dtype", OBSERVED_LITE_PREFILL_CASES)
def test_native_embedding_observed_lite_prefill_rows_are_exact_and_packed(m, id_dtype):
    device = _cuda()
    weight, ids = observed_lite_prefill_case(device, m, id_dtype)
    packed = nf12.encode(weight)
    module = nf12.NF12Embedding.from_weight(packed)
    assert_embedding_lookup_exact(module, weight, ids, check_invalid=m == 512)
    assert packed.nbytes < weight.nbytes
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}
    assert {name for name, _ in module.named_buffers()} == {"nf12_packed", "nf12_escapes"}
    assert all(buffer.dtype != torch.bfloat16 for _, buffer in module.named_buffers())


def test_native_rowmajor_embedding_shares_lite_prefill_cases():
    device = _cuda()
    weight, ids = observed_lite_prefill_case(device, 256, torch.int64)
    packed = nf12.encode(weight)
    row_packed, row_escapes, original, collisions = nf12.rowmajor_pack(packed)

    assert original == packed.num_escapes
    assert collisions >= 0
    assert row_escapes.shape == (2 * original + collisions, 4)
    assert (
        row_packed.nbytes + row_escapes.nbytes
        <= packed.nbytes + packed.escapes.nbytes + 8 * collisions
    )
    assert_embedding_lookup_exact(
        lambda values: nf12.rowmajor_embedding(
            values, row_packed, row_escapes, packed.exp_base
        ),
        weight,
        ids,
        check_invalid=True,
    )
    shaped_ids = (
        torch.arange(24, device=device, dtype=torch.int32)
        .remainder(weight.shape[0])
        .reshape(2, 3, 4)
        .transpose(0, 2)
    )
    assert not shaped_ids.is_contiguous()
    actual = nf12.rowmajor_embedding(
        shaped_ids, row_packed, row_escapes, packed.exp_base
    )
    assert tuple(actual.shape) == (*shaped_ids.shape, weight.shape[1])
    assert torch.equal(actual.view(torch.int16), F.embedding(shaped_ids, weight).view(torch.int16))


@pytest.mark.parametrize("n,m", [(384, 128), (384, 512), (512, 128), (512, 512)])
def test_native_linear_prefill_matches_torch_oracle(n, m):
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(304)
    weight = (torch.randn((n, 5120), generator=generator, device=device) * 0.02).bfloat16()
    x = (torch.randn((m, 5120), generator=generator, device=device) * 0.05).bfloat16()
    packed = nf12.encode(weight)
    actual = nf12.linear(x, packed)
    dense = F.linear(x, weight)
    fp64 = F.linear(x.double(), weight.double())
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.float(), fp64.float(), rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(actual.float(), dense.float(), rtol=2e-3, atol=2e-3)
    # This shape takes call-local decode + cuBLAS on SM80, matching the dense
    # Torch call bit for bit. SM89 keeps the native reduction, whose FP32 sum
    # order can round to a different BF16 value without exceeding the oracle
    # error bound above.
    if torch.cuda.get_device_capability(device) == (8, 0):
        assert torch.equal(actual, dense)
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}


def test_native_compressor_decode_matches_dense_and_sampled_fp64():
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(2512)
    weight = (torch.randn((512, 5120), generator=generator, device=device) * 0.02).bfloat16()
    x = (torch.randn((6, 5120), generator=generator, device=device) * 0.05).bfloat16()
    packed = nf12.encode(weight)
    actual = nf12.linear(x, packed)
    dense = F.linear(x, weight)
    torch.testing.assert_close(actual, dense, rtol=2e-3, atol=2e-3)
    sample = torch.tensor([0, 7, 128, 255, 511], device=device)
    fp64 = F.linear(x.double(), weight.index_select(0, sample).double())
    torch.testing.assert_close(actual.index_select(1, sample).float(), fp64.float(),
                               rtol=2e-3, atol=2e-3)


def test_native_full_vocabulary_head_matches_dense_torch():
    device = _cuda()
    if torch.cuda.mem_get_info(device)[0] < 4_000_000_000:
        pytest.skip("full vocabulary head needs at least 4 GB free GPU memory")
    generator = torch.Generator(device=device).manual_seed(310)
    weight = (torch.randn((129280, 5120), generator=generator, device=device) * 0.02).bfloat16()
    x = (torch.randn((5, 5120), generator=generator, device=device) * 0.05).bfloat16()
    packed = nf12.encode(weight)
    actual = nf12.linear(x, packed)
    oracle = F.linear(x.float(), weight.float())
    torch.testing.assert_close(actual.float(), oracle, rtol=2e-3, atol=2e-3)
    assert torch.equal(actual.topk(8, dim=-1).indices,
                       oracle.bfloat16().topk(8, dim=-1).indices)
    ids = torch.tensor([0, 21, 129279], device=device)
    assert torch.equal(nf12.embedding(ids, packed).view(torch.int16),
                       F.embedding(ids, weight).view(torch.int16))


_CUDA_SYNC_SHAPES = [
    (1, 128, 2048),   # SM103 one-row GEMV
    (1, 512, 512),    # SM103 four-row GEMV
    (2, 512, 64),     # direct, minimum K
    (8, 512, 192),    # direct, non-256-aligned K
    (6, 128, 7168),   # clustered direct
    (2, 4096, 768),   # asynchronous, three stages
    (8, 3072, 4096),  # asynchronous, eight stages
    (8, 6144, 4096),  # escape staging when three CTAs per SM fit
    (9, 512, 512),    # outside specialized M range
]

_SM89_CALIBRATION_SHAPES = [
    (2048, 2048),
    (512, 2048),
    (2048, 8192),
]


@pytest.mark.parametrize("m,n,k", _CUDA_SYNC_SHAPES)
@pytest.mark.parametrize("static_weights", [False, True])
def test_cuda_sync_linear_matches_twin_and_torch(m, n, k, static_weights):
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(20261113 + m + n + k)
    dense = (torch.randn((n, k), generator=generator, device=device) * 0.02).bfloat16()
    dense[0, 0], dense[-1, -1] = -0.0, 2.0**-20
    packed = nf12.encode(dense)
    assert packed.num_escapes > 0
    assert torch.equal(nf12.decode(packed).view(torch.int16), dense.view(torch.int16))
    x = (torch.randn((m, k), generator=generator, device=device) * 0.05).bfloat16()
    bias = (torch.randn((n,), generator=generator, device=device) * 0.01).bfloat16()
    actual = nf12.linear(x, packed, bias, static_weights=static_weights)
    twin = torch.ops.nf12.linear_bf16t(x, nf12.pack_bf16t(dense), bias)
    assert actual.dtype == x.dtype
    assert torch.equal(actual.view(torch.int16), twin.view(torch.int16))
    oracle = F.linear(x.double(), dense.double(), bias.double())
    torch.testing.assert_close(actual.double(), oracle, rtol=2e-3, atol=2e-3)
    assert torch.equal(nf12.linear(x, packed, bias, static_weights=static_weights), actual)
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}


@pytest.mark.parametrize("n,k", _SM89_CALIBRATION_SHAPES)
@pytest.mark.parametrize("static_weights", [False, True])
def test_sm89_calibration_schedule_matches_bf16_twin_and_torch(n, k, static_weights):
    device = _cuda()
    if torch.cuda.get_device_capability(device) != (8, 9):
        pytest.skip("the calibration schedule override is specific to SM89")
    generator = torch.Generator(device=device).manual_seed(20261116 + n + k)
    dense = (torch.randn((n, k), generator=generator, device=device) * 0.02).bfloat16()
    dense[0, 0], dense[-1, -1] = -0.0, 2.0**-20
    packed = nf12.encode(dense)
    x = (torch.randn((512, k), generator=generator, device=device) * 0.05).bfloat16()
    bias = (torch.randn((n,), generator=generator, device=device) * 0.01).bfloat16()

    actual = nf12.linear(x, packed, bias, static_weights=static_weights)
    twin = torch.ops.nf12.linear_bf16t(x, nf12.pack_bf16t(dense), bias)

    assert torch.equal(actual.view(torch.int16), twin.view(torch.int16))
    oracle = F.linear(x.double(), dense.double(), bias.double())
    torch.testing.assert_close(actual.double(), oracle, rtol=2e-3, atol=2e-3)
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}


@pytest.mark.parametrize("static_weights", [False, True])
def test_cuda_sync_short_k_prefill_matches_torch(static_weights):
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(20261115)
    dense = (torch.randn((512, 128), generator=generator, device=device) * 0.02).bfloat16()
    packed = nf12.encode(dense)
    x = (torch.randn((64, 128), generator=generator, device=device) * 0.05).bfloat16()
    actual = nf12.linear(x, packed, static_weights=static_weights)
    oracle = F.linear(x.double(), dense.double())
    torch.testing.assert_close(actual.double(), oracle, rtol=2e-3, atol=2e-3)
    if torch.cuda.get_device_capability(device) == (10, 3):
        assert torch.equal(actual.view(torch.int16), F.linear(x, dense).view(torch.int16))


@pytest.mark.parametrize("m,n,k", [(1, 128, 2048), (2, 512, 192), (2, 4096, 768)])
@pytest.mark.parametrize("static_weights", [False, True])
def test_cuda_sync_graph_replays_changed_inputs(m, n, k, static_weights):
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(20261114 + m + n + k)
    dense = (torch.randn((n, k), generator=generator, device=device) * 0.02).bfloat16()
    dense[-1, -1] = 2.0**-20
    packed = nf12.encode(dense)
    x = (torch.randn((m, k), generator=generator, device=device) * 0.05).bfloat16()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            nf12.linear(x, packed, static_weights=static_weights)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = nf12.linear(x, packed, static_weights=static_weights)
    torch.cuda.current_stream(device).wait_stream(stream)
    for _ in range(3):
        x.neg_()
        graph.replay()
        oracle = F.linear(x.double(), dense.double())
        torch.testing.assert_close(actual.double(), oracle, rtol=2e-3, atol=2e-3)
    module = nf12.NF12Linear.from_weight(packed)
    module(x)
    module(x)
    assert {name for name, _ in module.named_buffers()} == {"nf12_packed", "nf12_escapes"}
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}


@pytest.mark.parametrize("n,k", [(384, 5120), (512, 5120), (5120, 5120), (129280, 5120), (128, 2048)])
def test_staged_b1_matches_independent_rows_and_torch(n, k):
    device = _cuda()
    if (n, k) == (128, 2048) and torch.cuda.get_device_capability(device) != (10, 3):
        pytest.skip("the 128x2048 staged-B1 GEMV route requires SM103")
    if n >= 129280 and torch.cuda.mem_get_info(device)[0] < 4_000_000_000:
        pytest.skip("full vocabulary head needs at least 4 GB free GPU memory")
    generator = torch.Generator(device=device).manual_seed(851 + n)
    dense = (torch.randn((n, k), generator=generator, device=device) * 0.02).bfloat16()
    dense[0, 0] = -0.0
    dense[-1, -1] = 2.0**-20  # exercise escape decoding without a large outlier
    packed = nf12.encode(dense)
    assert torch.equal(nf12.decode(packed).view(torch.int16), dense.view(torch.int16))
    for m in (1, 2, 6, 8):
        x = (torch.randn((m, k), generator=generator, device=device) * 0.05).bfloat16()
        bias = (torch.randn((n,), generator=generator, device=device) * 0.01).bfloat16()
        expected = torch.cat([nf12.linear(x[i:i + 1], packed, bias) for i in range(m)])
        actual = nf12.linear_staged_b1(x, packed, bias)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        torch.testing.assert_close(actual.float(), F.linear(x.float(), dense.float(), bias.float()),
                                   rtol=2e-3, atol=2e-3)
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}
    with pytest.raises(ValueError, match="requires a BF16"):
        nf12.linear_staged_b1(torch.empty((9, k), device=device, dtype=torch.bfloat16), packed)


@pytest.mark.parametrize("n", [128, 384, 512, 5120])
@pytest.mark.parametrize("m", [2, 6, 8])
def test_fp32_staged_b1_matches_independent_rows_and_torch(n, m):
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(859 + n + m)
    dense = (torch.randn((n, 5120), generator=generator, device=device) * 0.02).bfloat16()
    dense[0, 0] = 2.0**10
    packed = nf12.encode(dense)
    x = torch.randn((m, 5120), generator=generator, device=device) * 0.05
    bias = torch.randn((n,), generator=generator, device=device) * 0.01
    expected = torch.cat([nf12.linear_fp32(x[i:i + 1], packed, bias) for i in range(m)])
    actual = nf12.linear_fp32_staged_b1(x, packed, bias)
    assert torch.equal(actual, expected)
    torch.testing.assert_close(actual, F.linear(x, dense.float(), bias), rtol=2e-3, atol=2e-3)
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}


@pytest.mark.parametrize("n", (128, 384))
def test_prepared_fp32_gate_matches_b1_and_fp64_oracle(n):
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(20261111)
    dense = (torch.randn((n, 5120), generator=generator, device=device) * 0.02).bfloat16()
    dense[0, 0] = -0.0
    dense[0, 7] = 2.0**10
    dense[-1, -1] = -(2.0**-20)
    packed = nf12.encode(dense)
    nf12.prepare_fp32_gate(packed)
    nf12.prepare_fp32_gate(packed)
    from gptqmodel_nfx.nf12._fp32 import _get_gate_view
    meta, low, escapes = _get_gate_view(packed)
    assert meta.dtype == torch.int32 and low.dtype == torch.uint8
    assert escapes.dtype == torch.int16
    assert meta.nbytes + low.nbytes == dense.nbytes * 3 // 4
    assert meta.nbytes + low.nbytes + escapes.nbytes < dense.nbytes
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}
    x = torch.randn((6, 5120), generator=generator, device=device) * 0.05
    bias = torch.randn((n,), generator=generator, device=device) * 0.01
    staged = nf12.linear_fp32_staged_b1(x, packed, bias)
    singles = torch.cat([nf12.linear_fp32(x[i:i + 1], packed, bias) for i in range(6)])
    assert torch.equal(staged, singles)
    fp64 = F.linear(x.double(), dense.double(), bias.double()).float()
    torch.testing.assert_close(staged, fp64, rtol=2e-3, atol=2e-3)
    assert torch.equal(staged.topk(8, -1).indices, fp64.topk(8, -1).indices)
    changed = x.clone()
    changed[2].mul_(1.7)
    assert torch.equal(nf12.linear_fp32_staged_b1(changed, packed, bias)[2],
                       nf12.linear_fp32(changed[2:3], packed, bias)[0])


def test_prepared_fp32_gate_discards_replaced_and_modified_weight():
    from gptqmodel_nfx.nf12._fp32 import _get_gate_view

    device = _cuda()
    dense = torch.full((128, 5120), 0.03125, dtype=torch.bfloat16, device=device)
    dense[1::2].neg_()
    original = nf12.encode(dense)
    replacement = nf12.encode(-dense)
    replacement_bytes = replacement.packed.clone()
    assert original.num_escapes == replacement.num_escapes == 0
    assert original.exp_base == replacement.exp_base
    weight = nf12.NF12Weight(original.packed.clone(), original.escapes.clone(), original.exp_base)
    x = torch.ones((6, 5120), dtype=torch.float32, device=device)

    nf12.prepare_fp32_gate(weight)
    torch.testing.assert_close(nf12.linear_fp32(x[:1], weight),
                               F.linear(x[:1], dense.float()), rtol=2e-3, atol=2e-3)

    weight.packed = replacement.packed
    weight.escapes = replacement.escapes
    assert _get_gate_view(weight) is None
    torch.testing.assert_close(nf12.linear_fp32(x[:1], weight),
                               F.linear(x[:1], -dense.float()), rtol=2e-3, atol=2e-3)
    nf12.prepare_fp32_gate(weight)
    torch.testing.assert_close(nf12.linear_fp32_staged_b1(x, weight),
                               F.linear(x, -dense.float()), rtol=2e-3, atol=2e-3)

    weight.packed.copy_(original.packed)
    assert _get_gate_view(weight) is None
    torch.testing.assert_close(nf12.linear_fp32(x[:1], weight),
                               F.linear(x[:1], dense.float()), rtol=2e-3, atol=2e-3)
    nf12.prepare_fp32_gate(weight)
    torch.testing.assert_close(nf12.linear_fp32_staged_b1(x, weight),
                               F.linear(x, dense.float()), rtol=2e-3, atol=2e-3)
    weight.packed.data.copy_(replacement_bytes)
    # ``.data`` writes bypass the version counter; explicit preparation is the
    # contract for this form of mutation.
    nf12.prepare_fp32_gate(weight)
    torch.testing.assert_close(nf12.linear_fp32_staged_b1(x, weight),
                               F.linear(x, -dense.float()), rtol=2e-3, atol=2e-3)
    assert set(vars(weight)) == {"packed", "escapes", "exp_base", "shape"}


def test_prepared_fp32_gate_reprepares_unversioned_inference_weight():
    device = _cuda()
    dense = torch.full((128, 5120), 0.03125, dtype=torch.bfloat16, device=device)
    replacement = nf12.encode(-dense)
    with torch.inference_mode():
        source = nf12.encode(dense)
        weight = nf12.NF12Weight(source.packed.clone(), source.escapes.clone(), source.exp_base)
    assert weight.packed.is_inference()
    x = torch.ones((1, 5120), dtype=torch.float32, device=device)
    nf12.prepare_fp32_gate(weight)
    with torch.inference_mode():
        weight.packed.copy_(replacement.packed)
    # Inference tensors have no version counter. Repeating this explicit
    # preparation is the cache-clear contract after an in-place edit.
    nf12.prepare_fp32_gate(weight)
    torch.testing.assert_close(nf12.linear_fp32(x, weight),
                               F.linear(x, -dense.float()), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("shape", [
    (32, 512), (32, 5120), (128, 5120), (384, 5120), (512, 5120),
])
def test_fp32_projection_from_packed_weight_matches_dense_torch(shape):
    device = _cuda()
    n, k = shape
    generator = torch.Generator(device=device).manual_seed(416 + n)
    weight = (torch.randn(shape, generator=generator, device=device) * 0.02).bfloat16()
    # Force escape groups at both ends of the weight; the FP32 kernel must
    # reconstruct their original BF16 bits before multiplication.
    weight[0, 0] = 2.0**10
    weight[-1, -1] = -(2.0**-20)
    x = (torch.randn((6, k), generator=generator, device=device) * 0.05).float()
    bias = (torch.randn((n,), generator=generator, device=device) * 0.01).float()
    packed = nf12.encode(weight)
    assert packed.num_escapes > 0

    actual = nf12.linear_fp32(x, packed, bias)
    oracle = F.linear(x, weight.float(), bias)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=2e-3)
    assert torch.equal(actual.topk(min(4, n), dim=-1).indices,
                       oracle.topk(min(4, n), dim=-1).indices)
    module = nf12.NF12Linear.from_weight(packed, bias.bfloat16())
    torch.testing.assert_close(module(x), F.linear(x, weight.float(), module.bias.float()),
                               rtol=2e-3, atol=2e-3)
    rows = torch.tensor([n - 1, 0, 2, n - 1], device=device, dtype=torch.int64)
    selected = nf12.linear_fp32(x, packed, bias, rows=rows)
    torch.testing.assert_close(selected, F.linear(x, weight.float(), bias)[..., rows],
                               rtol=2e-3, atol=2e-3)
    # An int64 ID outside int32 range must not wrap into a valid packed row.
    invalid = torch.tensor([2**32, -1], device=device, dtype=torch.int64)
    assert torch.equal(nf12.linear_fp32(x, packed, rows=invalid),
                       torch.zeros((x.shape[0], 2), device=device))
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}


@pytest.mark.parametrize("shape,m", [((384, 5120), 32), ((128, 512), 256)])
def test_fp32_prefill_crossover_matches_dense_torch_without_retained_weight(shape, m):
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(702 + m)
    weight = (torch.randn(shape, generator=generator, device=device) * 0.02).bfloat16()
    x = (torch.randn((m, shape[1]), generator=generator, device=device) * 0.05).float()
    packed = nf12.encode(weight)
    actual = nf12.linear_fp32(x, packed)
    oracle = F.linear(x, weight.float())
    assert torch.equal(actual, oracle)
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="Requires NVIDIA CUDA")
def test_fp32_native_prefill_without_triton(monkeypatch):
    from gptqmodel_nfx.nf12 import _fp32

    device = torch.device("cuda:0")
    monkeypatch.setattr(_fp32, "triton", None)
    weight = torch.randn((16, 64), device=device, dtype=torch.bfloat16)
    packed = SimpleNamespace(shape=weight.shape, device=device, decode_fp32=weight.float)
    bias = torch.randn(16, device=device)
    x = torch.randn((2, 128, 64), device=device)
    assert torch.equal(nf12.linear_fp32(x, packed, bias), F.linear(x, weight.float(), bias))
    assert nf12.linear_fp32(x[:0], packed).shape == (0, 128, 16)
    with pytest.raises(RuntimeError, match="need Triton"):
        nf12.linear_fp32(x[0, :1], packed)


def test_fp32_prefill_crossover_avoids_transient_bf16_weight_copy():
    device = _cuda()
    n, k, m = 4096, 4096, 16
    generator = torch.Generator(device=device).manual_seed(703)
    weight = (torch.randn((n, k), generator=generator, device=device) * 0.02).bfloat16()
    packed = nf12.encode(weight)
    del weight
    x = torch.randn((m, k), generator=generator, device=device) * 0.05

    nf12.linear_fp32(x, packed)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    actual = nf12.linear_fp32(x, packed)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()

    dense_bytes = n * k * actual.element_size()
    output_bytes = actual.numel() * actual.element_size()
    # The FP32 GEMM needs one dense FP32 operand. A transient dense BF16
    # decode would double the peak; the 16 MiB slack covers cuBLAS workspace
    # and allocator variance without admitting that second dense weight.
    assert peak - baseline <= dense_bytes + output_bytes + 16 * 2**20


@pytest.mark.parametrize("m", (256, 384, 512, 3072))
def test_fp32_main_gate_prefill_tensor_core_matches_torch_and_keeps_weight_packed(m):
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(41591 + m)
    weight = (torch.randn((384, 5120), generator=generator, device=device) * 0.02).bfloat16()
    weight[0, 0] = -0.0
    weight[0, 7] = 2.0**10
    weight[-1, -1] = -(2.0**-20)
    packed = nf12.encode(weight)
    assert packed.num_escapes > 0
    x = torch.randn((m, 5120), generator=generator, device=device) * 0.05
    bias = torch.randn((384,), generator=generator, device=device) * 0.01
    expected = F.linear(x, weight.float(), bias)
    actual = nf12.linear_fp32(x, packed, bias)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert torch.equal(actual.topk(8, dim=-1).indices, expected.topk(8, dim=-1).indices)
    sample_rows = torch.tensor((0, 1, m // 2, m - 1), device=device)
    oracle = F.linear(x.index_select(0, sample_rows).double(), weight.double(), bias.double())
    torch.testing.assert_close(actual.index_select(0, sample_rows).double(), oracle,
                               rtol=2e-3, atol=2e-3)
    changed = x.clone()
    changed[m // 2].mul_(1.7)
    changed_out = nf12.linear_fp32(changed, packed, bias)
    torch.testing.assert_close(changed_out[m // 2],
                               F.linear(changed[m // 2], weight.float(), bias),
                               rtol=2e-3, atol=2e-3)
    assert not torch.equal(changed_out[m // 2], actual[m // 2])
    assert torch.equal(nf12.decode(packed).view(torch.int16), weight.view(torch.int16))
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}
    torch.cuda.current_stream().synchronize()
    retained_before = torch.cuda.memory_allocated(device)
    repeated = nf12.linear_fp32(x, packed, bias)
    torch.cuda.current_stream().synchronize()
    retained_after = torch.cuda.memory_allocated(device)
    assert retained_after - retained_before <= repeated.nbytes + 1_048_576
    del repeated
    assert torch.cuda.memory_allocated(device) <= retained_before + 1_048_576


def test_fp32_main_gate_prefill_tensor_core_graph_and_3d_input():
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(41599)
    weight = (torch.randn((384, 5120), generator=generator, device=device) * 0.02).bfloat16()
    packed = nf12.encode(weight)
    x = torch.randn((2, 256, 5120), generator=generator, device=device) * 0.05
    reference = F.linear(x, weight.float())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = nf12.linear_fp32(x, packed)
    graph.replay()
    torch.testing.assert_close(captured, reference, rtol=2e-3, atol=2e-3)
    x.mul_(0.5)
    graph.replay()
    torch.testing.assert_close(captured, F.linear(x, weight.float()), rtol=2e-3, atol=2e-3)
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}


def _moe_oracle(x, w13, w2, topk_weights, topk_ids):
    """Dense Torch arithmetic with the documented BF16 stage boundaries."""
    result = torch.zeros((x.shape[0], w2.shape[1]), dtype=torch.float32, device=x.device)
    intermediate = w13.shape[1] // 2
    for token in range(x.shape[0]):
        for route in range(topk_ids.shape[1]):
            expert = int(topk_ids[token, route])
            hidden = F.linear(x[token].float(), w13[expert].float()).bfloat16()
            gated = (F.silu(hidden[:intermediate].float())
                     * hidden[intermediate:].float()).bfloat16()
            projected = F.linear(gated.float(), w2[expert].float())
            result[token] += (projected * topk_weights[token, route]).bfloat16().float()
    return result.bfloat16()


def test_native_fused_moe_matches_dense_torch_oracle():
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(23)
    x = (torch.randn((4, 64), generator=generator, device=device) * 0.05).bfloat16()
    w13 = (torch.randn((2, 128, 64), generator=generator, device=device) * 0.02).bfloat16()
    w2 = (torch.randn((2, 64, 64), generator=generator, device=device) * 0.02).bfloat16()
    topk_ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], device=device)
    topk_weights = torch.tensor([[0.6, 0.4], [0.8, 0.2], [0.1, 0.9], [0.5, 0.5]], device=device)
    packed13, packed2 = nf12.encode_moe(w13), nf12.encode_moe(w2)
    assert torch.equal(packed13.decode().view(torch.int16), w13.view(torch.int16))
    assert torch.equal(packed2.decode().view(torch.int16), w2.view(torch.int16))

    actual = nf12.fused_moe(x, packed13, packed2, topk_weights, topk_ids)
    oracle = _moe_oracle(x, w13, w2, topk_weights, topk_ids)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=2e-3)


def _moe_graph_fixture(device, *, tokens=4, experts=2, k=128, inter=64, topk=1):
    generator = torch.Generator(device=device).manual_seed(4484 + tokens)
    x = (torch.randn((tokens, k), generator=generator, device=device) * 0.05).bfloat16()
    w13 = (torch.randn((experts, 2 * inter, k), generator=generator, device=device) * 0.02).bfloat16()
    w2 = (torch.randn((experts, k, inter), generator=generator, device=device) * 0.02).bfloat16()
    topk_ids = torch.randint(0, experts, (tokens, topk), generator=generator, device=device)
    topk_weights = torch.rand((tokens, topk), generator=generator, device=device)
    return x, w13, w2, topk_ids, topk_weights


def test_moe_forward_path_never_copies_offsets_to_the_host():
    """``moe_weight_view`` must not stage a D2H copy or synchronize the stream.

    That pair made every CUDA MoE forward wait for the device and made the ops
    uncapturable in a CUDA graph (issue #4547). Offsets are validated once by
    ``NF12MoEWeight``; the kernels bound the local escape index instead.
    """

    source = (
        Path(__file__).resolve().parents[1] / "gptqmodel_ext/nf12/csrc/torch/ops.cpp"
    ).read_text(encoding="utf-8")
    start = source.index("nf12_moe_weight_t moe_weight_view(")
    end = source.index("\n}\n", start)
    body = source[start:end]
    for forbidden in ("cudaMemcpyAsync", "cudaMemcpy", "cudaStreamSynchronize", "cudaStreamIsCapturing"):
        assert forbidden not in body, f"moe_weight_view must not call {forbidden}"
    # The three public MoE entry points share that view: fused_weight_view (used
    # twice by fused_moe), moe_linear and moe_decode.
    assert source.count("moe_weight_view(packed") == 3
    assert "fused_weight_view(packed13" in source and "fused_weight_view(packed2" in source


@pytest.mark.parametrize("tokens", [1, 4])
def test_moe_ops_capture_into_cuda_graphs(tokens):
    """A captured MoE forward must replay, which requires zero host syncs."""

    device = _cuda()
    x, w13, w2, topk_ids, topk_weights = _moe_graph_fixture(device, tokens=tokens)
    packed13, packed2 = nf12.encode_moe(w13), nf12.encode_moe(w2)
    sorted_ids, expert_offsets = nf12.moe_align(topk_ids, w13.shape[0])

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        eager = nf12.fused_moe(x, packed13, packed2, topk_weights, topk_ids)
        nf12.moe_linear(x, packed13, expert_offsets, gather=sorted_ids, scatter=sorted_ids)
    stream.synchronize()
    torch.testing.assert_close(eager, _moe_oracle(x, w13, w2, topk_weights, topk_ids), rtol=2e-3, atol=2e-3)

    fused_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(fused_graph, stream=stream):
        captured = nf12.fused_moe(x, packed13, packed2, topk_weights, topk_ids)
    linear_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(linear_graph, stream=stream):
        captured_linear = nf12.moe_linear(
            x, packed13, expert_offsets, gather=sorted_ids, scatter=sorted_ids
        )
    torch.cuda.current_stream(device).wait_stream(stream)

    x.mul_(0.5)
    topk_weights.mul_(0.75)
    fused_graph.replay()
    linear_graph.replay()
    torch.testing.assert_close(
        captured, _moe_oracle(x, w13, w2, topk_weights, topk_ids), rtol=2e-3, atol=2e-3
    )
    replayed_eager = nf12.moe_linear(
        x, packed13, expert_offsets, gather=sorted_ids, scatter=sorted_ids
    )
    torch.testing.assert_close(captured_linear, replayed_eager, rtol=2e-3, atol=2e-3)


def _moe_linear_oracle(x, weight, expert_offsets):
    """Independent fp64 row oracle for ``moe_linear`` without gather/scatter."""

    out = torch.zeros((x.shape[0], weight.shape[1]), dtype=torch.float64, device=x.device)
    for expert in range(weight.shape[0]):
        lo = int(expert_offsets[expert])
        hi = int(expert_offsets[expert + 1])
        if hi > lo:
            out[lo:hi] = F.linear(x[lo:hi].double(), weight[expert].double())
    return out.bfloat16()


def test_moe_escape_offsets_are_clamped_on_device():
    """A corrupt offset pair must not walk before the escape table.

    The host check that used to reject this also synchronized every forward, so
    the bound moved to the kernels: the base is clamped to the table start and a
    decreasing pair yields an empty slice.
    """

    device = _cuda()
    x, w13, _w2, topk_ids, _topk_weights = _moe_graph_fixture(device)
    w13 = w13.clone()
    w13[0, 0, 0] = 2.0**-20
    w13[1, 3, 5] = 2.0**-20
    weight = nf12.encode_moe(w13)
    escapes = weight.escapes
    escape_offsets = weight.escape_offsets
    assert escapes.shape[0] > 0, "fixture must exercise the escape table"
    rows = escapes.shape[0]
    assert int(escape_offsets[-1]) == rows
    _sorted, expert_offsets = nf12.moe_align(topk_ids, w13.shape[0])

    def run(offsets):
        return torch.ops.nf12.moe_linear(
            x, weight.packed, escapes, offsets, weight.exp_base, expert_offsets, None, 1, None, None, False
        )

    reference = run(escape_offsets)
    torch.testing.assert_close(reference, _moe_linear_oracle(x, w13, expert_offsets), rtol=2e-3, atol=2e-3)

    negative = escape_offsets.clone()
    negative[0] = -2
    torch.testing.assert_close(run(negative), reference, rtol=0, atol=0)

    decreasing = escape_offsets.clone()
    decreasing[1] = 0
    empty_first = torch.zeros_like(escape_offsets)
    empty_first[-1] = rows
    torch.testing.assert_close(run(decreasing), run(empty_first), rtol=0, atol=0)


def test_large_markov_shortlist_uses_packed_selected_rows():
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(902)
    weight = (torch.randn((129280, 256), generator=generator, device=device) * 0.02).bfloat16()
    packed = nf12.encode(weight)
    ids = torch.randperm(weight.shape[0], generator=generator, device=device)[:8192]
    x = (torch.randn((1, 256), generator=generator, device=device) * 0.05).float()
    actual = nf12.linear_fp32(x, packed, rows=ids)
    oracle = F.linear(x, weight.index_select(0, ids).float())
    assert actual.shape == (1, 8192)
    torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=2e-3)


def test_full_markov_fp32_single_row_matches_dense_torch():
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(1101)
    weight = (torch.randn((129280, 256), generator=generator, device=device) * 0.02).bfloat16()
    x = (torch.randn((1, 256), generator=generator, device=device) * 0.05).float()
    packed = nf12.encode(weight)
    actual = nf12.linear_fp32(x, packed)
    oracle = F.linear(x, weight.float())
    torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=2e-3)
    assert torch.equal(actual.argmax(-1), oracle.argmax(-1))
    ids = torch.tensor([0, 17, 129279], device=device)
    assert torch.equal(nf12.embedding(ids, packed).view(torch.int16),
                       F.embedding(ids, weight).view(torch.int16))


@pytest.mark.parametrize("m", [1, 5, 16])
def test_full_markov_bf16_input_fp32_output_matches_dense_torch(m):
    device = _cuda()
    generator = torch.Generator(device=device).manual_seed(1201 + m)
    weight = (torch.randn((129280, 256), generator=generator, device=device) * 0.02).bfloat16()
    weight[0, 0] = 2.0**10
    weight[-1, -1] = -(2.0**-20)
    x = (torch.randn((m, 256), generator=generator, device=device) * 0.05).bfloat16()
    bias = (torch.randn((129280,), generator=generator, device=device) * 0.001).float()
    packed = nf12.encode(weight)
    assert packed.num_escapes > 0
    actual = nf12.linear_bf16_fp32(x, packed, bias)
    oracle = F.linear(x.float(), weight.float(), bias)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=2e-3)
    assert torch.equal(actual.argmax(-1), oracle.argmax(-1))
    sample = torch.cat((torch.arange(0, 129280, 1024, device=device),
                        torch.tensor([129279], device=device)))
    fp64 = F.linear(x.double(), weight.index_select(0, sample).double(),
                    bias.index_select(0, sample).double())
    torch.testing.assert_close(actual.index_select(1, sample).double(), fp64,
                               rtol=2e-5, atol=2e-6)
    assert set(vars(packed)) == {"packed", "escapes", "exp_base", "shape"}


def test_shape_contract_rejects_non_matrix_bf16_weights():
    device = _cuda()
    with pytest.raises(ValueError, match="multiple of 16"):
        nf12.encode(torch.zeros((1, 64), dtype=torch.bfloat16, device=device))
    with pytest.raises(ValueError, match="multiple of 64"):
        nf12.encode(torch.zeros((16, 65), dtype=torch.bfloat16, device=device))
