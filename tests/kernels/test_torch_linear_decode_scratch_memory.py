# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound the transient planes of the non-contiguous Torch 2/4/8-bit decode.

``_decode_248_weight`` must keep the per-row gather path for a permuted
``g_idx``, but that path used to materialize full ``[in_features,
out_features]`` code, zero-point, scale and promotion planes beside the
decoded weight.  The decoder now unpacks and applies one bounded input-row
chunk at a time.  These tests pin bitwise equality with an independent
unpacker, the output dtype, the scales gradient and the CPU live-byte peak.
"""

from __future__ import annotations

import gc
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.torch import _decode_248_weight
from tests.test_torch_weight_storage import build_case


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of CPU tensor storages produced during one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _operands(
    bits: int,
    in_features: int,
    out_features: int,
    group_size: int,
    *,
    seed: int = 7,
):
    generator = torch.Generator().manual_seed(seed)
    pack_factor = 32 // bits
    maxq = (1 << bits) - 1
    dequant_dtype = torch.int16 if bits == 8 else torch.int8
    rows = (in_features + pack_factor - 1) // pack_factor
    num_groups = (in_features + group_size - 1) // group_size

    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (rows, out_features),
        generator=generator,
        dtype=torch.int32,
    )
    zeros = torch.randint(
        0,
        maxq + 1,
        (num_groups, out_features),
        generator=generator,
        dtype=dequant_dtype,
    )
    scales = (
        torch.rand(num_groups, out_features, generator=generator) * 0.02 + 1e-4
    ).to(torch.float16)
    # A permuted group assignment keeps the gather path instead of the
    # canonical contiguous-group broadcast.
    g_idx = (torch.randperm(in_features, generator=generator) // group_size).to(
        torch.int64
    )
    shifts = torch.arange(0, 32, bits, dtype=torch.int32).reshape(1, pack_factor, 1)
    return qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype


def _unpack_codes(qweight, shifts, maxq, dequant_dtype, in_features):
    rows = []
    for shift in shifts.flatten().tolist():
        rows.append((qweight.long() >> shift) & maxq)
    codes = torch.stack(rows, dim=1).reshape(qweight.shape[0] * shifts.shape[1], -1)
    return codes[:in_features].to(dequant_dtype)


def _independent_decode(codes, zeros, g_idx, scales, decode_dtype):
    if decode_dtype == scales.dtype:
        return scales[g_idx] * (codes - zeros[g_idx])
    work_dtype = (
        torch.float32
        if decode_dtype in (torch.float16, torch.bfloat16)
        else decode_dtype
    )
    return (
        scales.to(work_dtype)[g_idx]
        * (codes.to(work_dtype) - zeros.to(work_dtype)[g_idx])
    ).to(decode_dtype)


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize(
    "decode_dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
)
@pytest.mark.parametrize(
    "in_features,out_features,group_size",
    [
        (192, 64, 32),
        (17, 32, 32),  # padded final packing word
        (48, 32, 32),  # trailing partial group
        (64, 64, 64),  # one full group
    ],
)
def test_noncontiguous_decode_matches_independent_oracle(
    bits, decode_dtype, in_features, out_features, group_size
):
    qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype = _operands(
        bits, in_features, out_features, group_size
    )
    codes = _unpack_codes(qweight, shifts, maxq, dequant_dtype, in_features)
    expected = _independent_decode(codes, zeros, g_idx, scales, decode_dtype)

    actual = _decode_248_weight(
        qweight,
        zeros,
        g_idx,
        scales,
        pack_factor=pack_factor,
        wf_unsqueeze_neg_one=shifts,
        dequant_dtype=dequant_dtype,
        maxq=maxq,
        in_features=in_features,
        decode_dtype=decode_dtype,
        num_itr=1,
        contiguous_group_size=None,
    )
    assert actual.dtype is decode_dtype
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("decode_dtype", [torch.float16, torch.bfloat16])
def test_noncontiguous_decode_preserves_scale_gradient(decode_dtype):
    in_features, out_features, group_size = 128, 64, 32
    qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype = _operands(
        4, in_features, out_features, group_size
    )
    scales = scales.clone().requires_grad_(True)

    actual = _decode_248_weight(
        qweight,
        zeros,
        g_idx,
        scales,
        pack_factor=pack_factor,
        wf_unsqueeze_neg_one=shifts,
        dequant_dtype=dequant_dtype,
        maxq=maxq,
        in_features=in_features,
        decode_dtype=decode_dtype,
        num_itr=1,
        contiguous_group_size=None,
    )
    actual.float().square().sum().backward()

    reference_scales = scales.detach().clone().requires_grad_(True)
    codes = _unpack_codes(qweight, shifts, maxq, dequant_dtype, in_features)
    expected = _independent_decode(
        codes, zeros, g_idx, reference_scales, decode_dtype
    )
    expected.float().square().sum().backward()

    assert scales.grad is not None
    # Half-precision scale gradients reduce across rows in the chunk order,
    # so the last few ULPs can differ from the single-plane reference while
    # the decoded values themselves stay bitwise equal.
    torch.testing.assert_close(
        scales.grad, reference_scales.grad, rtol=5e-3, atol=5e-3
    )


def test_noncontiguous_decode_peak_is_bounded():
    in_features, out_features, group_size = 2048, 4096, 128
    qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype = _operands(
        4, in_features, out_features, group_size, seed=17
    )
    gc.collect()
    probe = _LiveBytesProbe(ignore=(qweight, zeros, g_idx, scales, shifts))
    with torch.inference_mode(), probe:
        output = _decode_248_weight(
            qweight,
            zeros,
            g_idx,
            scales,
            pack_factor=pack_factor,
            wf_unsqueeze_neg_one=shifts,
            dequant_dtype=dequant_dtype,
            maxq=maxq,
            in_features=in_features,
            decode_dtype=torch.bfloat16,
            num_itr=1,
            contiguous_group_size=None,
        )
    output_bytes = output.untyped_storage().nbytes()
    del output
    # The unmodified full-plane gather peaks at 6.5x the decoded weight; the
    # row-chunked path holds the 16 MiB output plus one bounded 32 MiB chunk.
    assert probe.peak <= 4 * output_bytes, (
        f"non-contiguous decode peaked at {probe.peak / MIB:.2f} MiB "
        f"for a {output_bytes / MIB:.2f} MiB output"
    )


@pytest.mark.parametrize(
    "in_features,out_features",
    [(0, 32), (128, 0)],
    ids=["empty-input", "empty-output"],
)
def test_noncontiguous_decode_handles_empty_dimensions(in_features, out_features):
    qweight, zeros, g_idx, scales, shifts, pack_factor, maxq, dequant_dtype = _operands(
        4, in_features, out_features, 32
    )
    actual = _decode_248_weight(
        qweight,
        zeros,
        g_idx,
        scales,
        pack_factor=pack_factor,
        wf_unsqueeze_neg_one=shifts,
        dequant_dtype=dequant_dtype,
        maxq=maxq,
        in_features=in_features,
        decode_dtype=torch.bfloat16,
        num_itr=1,
        contiguous_group_size=None,
    )
    assert actual.shape == (in_features, out_features)
    assert actual.dtype is torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture requires CUDA")
@pytest.mark.parametrize("decode_dtype", [torch.float16, torch.bfloat16])
def test_noncontiguous_forward_cuda_graph_replay(decode_dtype):
    module, _ = build_case(
        bits=4,
        dtype=decode_dtype,
        group_size=32,
        in_features=256,
        out_features=128,
    )
    device = torch.device("cuda")
    module = module.to(device).eval()
    module.enable_streaming(False)
    activation = torch.randn(
        4, module.in_features, dtype=decode_dtype, device=device
    )

    with torch.inference_mode():
        eager = module(activation)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = module(activation)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, eager)

        activation.copy_(torch.randn_like(activation))
        graph.replay()
        torch.cuda.synchronize()
        replayed = captured.clone()
        expected = module(activation)
        torch.cuda.synchronize()

    assert torch.equal(replayed, expected)
