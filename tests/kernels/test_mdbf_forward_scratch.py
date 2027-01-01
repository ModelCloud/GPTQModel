# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded transient scratch for MDBF Torch and Triton forward paths."""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear
from gptqmodel.nn_modules.qlinear.mdbf_triton import MDBFTritonLinear
from gptqmodel.quantization.mdbf import decode_factor
from gptqmodel.quantization.mdbf_triton_kernel import (
    TRITON_AVAILABLE,
    mdbf_triton_split_or_accumulate,
)


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors returned by Torch ops."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self.allocated = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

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
            self.allocated += storage.nbytes()
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self.live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _state_for(module, seed=0):
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for name, tensor in module.named_buffers():
        if tensor is None:
            continue
        if "signs" in name:
            value = torch.randint(0, 256, tensor.shape, generator=generator, dtype=torch.uint8)
        elif name == "bias":
            value = torch.randn(tensor.shape, generator=generator) * 0.1
        else:
            value = (torch.randn(tensor.shape, generator=generator) * 0.1).half()
        state[name] = value
    return state


def _module(cls, in_features, out_features, *, seed=0):
    module = cls(
        1,
        in_features,
        out_features,
        bias=True,
        target_bits=1.5,
        envelope_rank=2,
        paths=1,
        admm_steps=0,
        register_buffers=True,
    )
    module.load_state_dict(_state_for(module, seed))
    return module.eval()


def _torch_reference(module, inputs):
    """Pre-change Torch forward, using the public factor decoder."""

    rows = inputs.reshape(-1, module.in_features).float()
    output = rows.new_zeros((rows.shape[0], module.out_features))
    for path in range(module._recipe.paths):
        left = decode_factor(
            module.mdbf_u_signs[path],
            module.mdbf_u_row[path],
            module.mdbf_u_rank[path],
        )
        right = decode_factor(
            module.mdbf_v_signs[path],
            module.mdbf_v_row[path],
            module.mdbf_v_rank[path],
        )
        output = torch.addmm(output, rows @ right, left.T)
    if module.bias is not None:
        output = output + module.bias.float()
    return output.to(inputs.dtype).reshape(*inputs.shape[:-1], module.out_features)


def _probe(fn, module, inputs):
    with torch.inference_mode():
        for _ in range(2):
            fn()
    torch.cuda.synchronize()
    ignore = [inputs, *(buffer for buffer in module.buffers() if buffer is not None)]
    probe = _LiveBytesProbe(ignore=ignore)
    with torch.inference_mode(), probe:
        output = fn()
    torch.cuda.synchronize()
    return probe.peak, output


def test_torch_forward_scratch_is_bounded_and_bitwise():
    module = _module(MDBFLinear, 512, 512)
    inputs = torch.randn(16, 512, dtype=torch.float16)
    with torch.no_grad():
        expected = _torch_reference(module, inputs)
    probe = _LiveBytesProbe(ignore=(inputs, *module.buffers()))
    with torch.no_grad(), probe:
        actual = module(inputs)
    # The pre-change path kept the full sign mask and its float copy beside
    # the amplitude (2.86 MiB at this shape); the bounded path holds 1.58 MiB.
    assert probe.peak < 2.2 * MIB, f"MDBF Torch forward held {probe.peak / MIB:.2f} MiB"
    assert torch.equal(actual, expected)


def test_bounded_decode_matches_decode_factor():
    from gptqmodel.nn_modules.qlinear.mdbf import _decode_factor

    generator = torch.Generator().manual_seed(41)
    for rows, rank in ((17, 31), (65, 67), (1500, 129)):
        signs = torch.randint(0, 256, ((rows * rank + 7) // 8,), generator=generator, dtype=torch.uint8)
        for envelopes in (1, 2, 3):
            row_envelopes = (torch.randn(rows, envelopes, generator=generator) * 0.1).half()
            rank_envelopes = (torch.randn(rank, envelopes, generator=generator) * 0.1).half()
            expected = decode_factor(signs, row_envelopes, rank_envelopes)
            actual = _decode_factor(signs, row_envelopes, rank_envelopes)
            assert torch.equal(actual, expected)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_torch_cuda_prefill_scratch_is_bounded_and_bitwise():
    module = _module(MDBFLinear, 4096, 4096).cuda()
    inputs = torch.randn(2048, 4096, dtype=torch.float16, device="cuda")
    peak, actual = _probe(lambda: module(inputs), module, inputs)
    # Pre-change Torch held 264.3 MiB of live transient tensors at this shape.
    assert peak < 180 * MIB, f"MDBF Torch prefill held {peak / MIB:.2f} MiB"
    with torch.no_grad():
        expected = _torch_reference(module, inputs)
    assert torch.equal(actual, expected)


@pytest.mark.cuda
@pytest.mark.skipif(
    not TRITON_AVAILABLE or not torch.cuda.is_available(),
    reason="MDBF Triton forward requires Triton and a CUDA or ROCm GPU",
)
def test_triton_fp16_prefill_scratch_is_bounded_and_deterministic():
    module = _module(MDBFTritonLinear, 4096, 4096).cuda()
    inputs = torch.randn(2048, 4096, dtype=torch.float16, device="cuda")
    peak, actual = _probe(lambda: module(inputs), module, inputs)
    # Pre-change Triton allocated a full FP32 product beside the output
    # accumulator (134.7 MiB at this shape); in-place addmm holds 114.5 MiB.
    assert peak < 122 * MIB, f"MDBF Triton prefill held {peak / MIB:.2f} MiB"
    with torch.inference_mode():
        repeated = module(inputs)
    assert torch.equal(actual, repeated)


@pytest.mark.cuda
@pytest.mark.skipif(
    not TRITON_AVAILABLE or not torch.cuda.is_available(),
    reason="MDBF Triton split requires Triton and a CUDA or ROCm GPU",
)
def test_split_max_abs_scan_allocates_no_projection_plane():
    rows, columns, rank = 64, 97, 129
    generator = torch.Generator().manual_seed(73)
    projection = torch.randn(rows, rank, generator=generator, dtype=torch.float32).cuda()
    output = torch.randn(rows, columns, generator=generator, dtype=torch.float32).cuda()
    signs = torch.randint(0, 256, ((columns * rank + 7) // 8,), generator=generator, dtype=torch.uint8).cuda()
    row_envelopes = (torch.randn(columns, 2, generator=generator) * 0.1).half().cuda()
    rank_envelopes = (torch.randn(rank, 2, generator=generator) * 0.1).half().cuda()

    expected_high = projection.to(torch.float16)
    expected_low = (projection - expected_high.float()).to(torch.float16)
    expected_pair = torch.stack((expected_high, expected_low))
    expected_output = output.clone()

    # Warm the Triton launch so the probe measures only the call's Torch
    # allocations, not first-call compilation.
    mdbf_triton_split_or_accumulate(projection, output.clone(), signs, row_envelopes, rank_envelopes)
    torch.cuda.synchronize()

    probe = _LiveBytesProbe()
    with probe:
        pair = mdbf_triton_split_or_accumulate(projection, output, signs, row_envelopes, rank_envelopes)
    torch.cuda.synchronize()

    # The old path materialized projection.abs(), a full projection-sized FP32
    # plane (the same size as the required FP16 pair), so the call allocated
    # twice as much as it returned.  The max-abs scan must stay scalar.
    pair_bytes = pair.numel() * pair.element_size()
    assert probe.allocated < 1.5 * pair_bytes, (
        f"split allocated {probe.allocated / MIB:.2f} MiB for a {pair_bytes / MIB:.2f} MiB pair"
    )
    assert torch.equal(pair, expected_pair)
    assert torch.equal(output, expected_output)


@pytest.mark.cuda
@pytest.mark.skipif(
    not TRITON_AVAILABLE or not torch.cuda.is_available(),
    reason="MDBF Triton split requires Triton and a CUDA or ROCm GPU",
)
@pytest.mark.parametrize(
    "special,expect_split",
    [
        (0.0, True),
        (-0.0, True),
        (65504.0, True),
        (65505.0, False),
        (float("inf"), False),
        (float("-inf"), False),
        (float("nan"), False),
    ],
)
def test_split_max_abs_scan_boundaries(special, expect_split):
    rows, columns, rank = 4, 8, 8
    projection = torch.ones((rows, rank), dtype=torch.float32, device="cuda")
    projection[0, 0] = special
    output = torch.zeros((rows, columns), dtype=torch.float32, device="cuda")
    signs = torch.zeros((columns * rank + 7) // 8, dtype=torch.uint8, device="cuda")
    row_envelopes = torch.ones((columns, 1), dtype=torch.float16, device="cuda")
    rank_envelopes = torch.ones((rank, 1), dtype=torch.float16, device="cuda")

    pair = mdbf_triton_split_or_accumulate(projection, output, signs, row_envelopes, rank_envelopes)
    if expect_split:
        high = projection.to(torch.float16)
        low = (projection - high.float()).to(torch.float16)
        assert torch.equal(pair, torch.stack((high, low)))
        assert not output.count_nonzero()
    else:
        assert not pair.count_nonzero()
        oracle = projection.double().sum(dim=1, keepdim=True).expand(rows, columns).float()
        torch.testing.assert_close(output, oracle, rtol=0, atol=0, equal_nan=True)


def test_mdbf_decode_releases_sign_scratch_between_chunks():
    from gptqmodel.nn_modules.qlinear.mdbf import _decode_factor

    # Two full 1024-row chunks and a ragged tail. The FP32 amplitude is
    # 4 MiB, one byte mask is 0.5 MiB and one FP32 sign tile is 2 MiB.
    rows, rank = 2049, 512
    generator = torch.Generator().manual_seed(42)
    signs = torch.randint(0, 256, (rows * rank // 8,), generator=generator, dtype=torch.uint8)
    row_envelopes = torch.randn(rows, 2, generator=generator).half()
    rank_envelopes = torch.randn(rank, 2, generator=generator).half()
    expected = decode_factor(signs, row_envelopes, rank_envelopes)
    probe = _LiveBytesProbe(ignore=(signs, row_envelopes, rank_envelopes))
    with torch.inference_mode(), probe:
        actual = _decode_factor(signs, row_envelopes, rank_envelopes)
    assert torch.equal(actual, expected)
    assert probe.peak < 7 * MIB, f"MDBF decode held {probe.peak / MIB:.2f} MiB"
