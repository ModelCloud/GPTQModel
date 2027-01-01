# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound SINQ NF4/NF3 packing scratch without changing packed bytes.

The codebook packer used to widen the whole source weight to FP32, allocate a
full int32 code matrix, and copy the codes into another full FP32 weight before
the shared packer recovered them.  These tests pin the bounded uint8 streaming
path, compare the packed words with an independent bit-stream oracle, and fail
on the old full-plane implementation.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.quantization.sinq import NF3_CODEBOOK, NF4_CODEBOOK


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA or ROCm GPU required"
)


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops during one call."""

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
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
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
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _module(
    codebook: str,
    bits: int,
    in_features: int,
    out_features: int,
    group_size: int,
    *,
    bias: bool = False,
) -> SinqLinear:
    return SinqLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        register_buffers=False,
        dtype=torch.bfloat16,
        compile=False,
        codebook=codebook,
    )


def _metadata(in_features: int, out_features: int, group_size: int):
    groups = (in_features + group_size - 1) // group_size
    scales = torch.rand(out_features, groups, dtype=torch.float32) * 0.01 + 0.001
    zeros = torch.randn(out_features, groups, dtype=torch.float32) * 0.1
    g_idx = (torch.arange(in_features, dtype=torch.int32) // group_size)
    sinq_scale = torch.rand(in_features, dtype=torch.float32) * 0.5 + 0.5
    return scales, zeros, g_idx, sinq_scale


def _oracle_codes(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    g_idx: torch.Tensor,
    codebook: str,
) -> torch.Tensor:
    levels = torch.tensor(
        NF4_CODEBOOK if codebook == "nf4" else NF3_CODEBOOK, dtype=torch.float32
    )
    step = scales.T[g_idx.long()]
    zero = zeros.T[g_idx.long()]
    normalized = weight.detach().cpu().float().T / step + zero
    return (
        normalized.unsqueeze(-1)
        .sub(levels)
        .abs()
        .argmin(dim=-1)
        .T.to(torch.int32)
    )


def _assert_qweight_matches_codes(
    module: SinqLinear,
    codes: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    bits: int,
) -> None:
    """Decode each packed output column into an LSB-first bit stream."""

    mask = (1 << bits) - 1
    packed = module.qweight.T.tolist()
    assert len(packed) == out_features
    for packed_words, expected_row in zip(packed, codes.tolist(), strict=True):
        stream = sum(
            (word & 0xFFFFFFFF) << (i * 32)
            for i, word in enumerate(packed_words)
        )
        decoded = [(stream >> (i * bits)) & mask for i in range(in_features)]
        assert decoded == expected_row


def _pack_with_probe(
    module: SinqLinear,
    source: nn.Linear,
    scales,
    zeros,
    g_idx,
    sinq_scale,
    *,
    codes=None,
):
    ignored = [source.weight, scales, zeros, g_idx, sinq_scale]
    if codes is not None:
        ignored.append(codes)
    probe = _LiveBytesProbe(ignore=ignored)
    with torch.no_grad(), probe:
        module.pack(
            source,
            scales,
            zeros,
            g_idx,
            s_extra=sinq_scale,
            codes=codes,
        )
    return probe.peak


@pytest.mark.parametrize(
    ("codebook", "bits", "in_features", "out_features", "group_size"),
    [
        ("nf4", 4, 64, 32, 32),
        ("nf4", 4, 40, 24, 8),
        ("nf4", 4, 33, 24, 8),
        ("nf3", 3, 64, 32, 32),
    ],
)
@pytest.mark.parametrize("explicit", [False, True])
def test_sinq_codebook_pack_matches_independent_bitstream(
    codebook, bits, in_features, out_features, group_size, explicit
):
    torch.manual_seed(17)
    weight = torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.05
    bias = torch.randn(out_features, dtype=torch.float32) if out_features == 24 else None
    scales, zeros, g_idx, sinq_scale = _metadata(
        in_features, out_features, group_size
    )
    source = nn.Linear(in_features, out_features, bias=bias is not None)
    with torch.no_grad():
        source.weight.copy_(weight.float())
        if bias is not None:
            source.bias.copy_(bias)

    codes = None
    if explicit:
        codes = torch.randint(
            0,
            1 << bits,
            (out_features, in_features),
            dtype=torch.uint8,
        )
        expected_codes = codes.to(torch.int32)
    else:
        expected_codes = _oracle_codes(weight, scales, zeros, g_idx, codebook)

    module = _module(
        codebook,
        bits,
        in_features,
        out_features,
        group_size,
        bias=bias is not None,
    )
    _pack_with_probe(
        module, source, scales, zeros, g_idx, sinq_scale, codes=codes
    )
    module.post_init()

    _assert_qweight_matches_codes(
        module,
        expected_codes,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
    )
    assert module.qweight.dtype is torch.int32
    assert module.qzeros.shape == (
        (in_features + group_size - 1) // group_size,
        (out_features * bits + 31) // 32,
    )
    assert bool((module.qzeros == 0).all())
    assert torch.equal(module.g_idx, g_idx)
    if bias is not None:
        assert torch.equal(module.bias, bias)


@pytest.mark.parametrize(("codebook", "bits", "in_features", "out_features"), [
    ("nf4", 4, 64, 32),
    ("nf4", 4, 40, 24),
    ("nf3", 3, 64, 32),
])
def test_sinq_codebook_replay_and_explicit_codes_match(
    codebook, bits, in_features, out_features
):
    torch.manual_seed(23)
    group_size = 8 if in_features % 32 else 32
    weight = torch.randn(out_features, in_features, dtype=torch.float32) * 0.05
    scales, zeros, g_idx, sinq_scale = _metadata(
        in_features, out_features, group_size
    )
    source = nn.Linear(in_features, out_features, bias=False)
    with torch.no_grad():
        source.weight.copy_(weight)
    replay = _module(codebook, bits, in_features, out_features, group_size)
    replay.pack(source, scales, zeros, g_idx, s_extra=sinq_scale)
    replay.post_init()
    explicit = _module(codebook, bits, in_features, out_features, group_size)
    explicit.pack(
        source,
        scales,
        zeros,
        g_idx,
        s_extra=sinq_scale,
        codes=replay._unpack_weight_codes()[:in_features].T.to(torch.uint8),
    )
    for name in ("qweight", "qzeros", "scales", "g_idx", "sinq_scale", "sinq_zero"):
        assert torch.equal(
            getattr(replay, name), getattr(explicit, name)
        ), name


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_sinq_codebook_pack_workers_match(workers):
    torch.manual_seed(29)
    in_features, out_features, group = 256, 128, 64
    weight = torch.randn(out_features, in_features, dtype=torch.float32) * 0.05
    scales, zeros, g_idx, _ = _metadata(in_features, out_features, group)
    sinq_scale = torch.ones(in_features, dtype=torch.float32)
    source = nn.Linear(in_features, out_features, bias=False)
    with torch.no_grad():
        source.weight.copy_(weight)

    def pack(w):
        module = _module("nf4", 4, in_features, out_features, group)
        module.pack(
            source, scales, zeros, g_idx, s_extra=sinq_scale, workers=w
        )
        return module

    baseline = pack(1)
    candidate = pack(workers)
    for name in ("qweight", "qzeros", "scales", "g_idx", "sinq_scale", "sinq_zero"):
        assert torch.equal(getattr(baseline, name), getattr(candidate, name)), name


def test_sinq_codebook_replay_pack_bounds_full_planes():
    torch.manual_seed(5)
    in_features, out_features, group_size = 1024, 512, 128
    weight = torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.05
    scales, zeros, g_idx, sinq_scale = _metadata(
        in_features, out_features, group_size
    )
    source = nn.Linear(in_features, out_features, bias=False)
    with torch.no_grad():
        source.weight.copy_(weight.float())
    module = _module("nf4", 4, in_features, out_features, group_size)
    peak = _pack_with_probe(
        module, source, scales, zeros, g_idx, sinq_scale
    )
    # Old path held a full FP32 weight, int32 codes, and a second FP32 weight
    # (~39 MiB here).  Streaming blocks keep peak near 7 MiB.
    assert peak < 12 * MIB, f"codebook replay pack peak {peak / MIB:.2f} MiB"


def test_sinq_codebook_explicit_pack_bounds_full_planes():
    torch.manual_seed(6)
    in_features, out_features, group = 2048, 2048, 128
    weight = torch.randn(out_features, in_features, dtype=torch.bfloat16) * 0.05
    scales, zeros, g_idx, _ = _metadata(in_features, out_features, group)
    sinq_scale = torch.ones(in_features, dtype=torch.float32)
    codes = torch.randint(
        0, 16, (out_features, in_features), dtype=torch.uint8
    )
    source = nn.Linear(in_features, out_features, bias=False)
    with torch.no_grad():
        source.weight.copy_(weight.float())
    module = _module("nf4", 4, in_features, out_features, group)
    peak = _pack_with_probe(
        module, source, scales, zeros, g_idx, sinq_scale, codes=codes
    )
    # Old explicit-code path copied the full codes matrix to FP32 (~29 MiB
    # peak); chunked packing stays under the 18 MiB bound.
    assert peak < 18 * MIB, f"codebook explicit pack peak {peak / MIB:.2f} MiB"


def test_sinq_codebook_explicit_codes_reject_out_of_range_without_mutation():
    in_features, out_features, group = 64, 32, 32
    scales, zeros, g_idx, _ = _metadata(in_features, out_features, group)
    sinq_scale = torch.ones(in_features, dtype=torch.float32)
    codes = torch.zeros(out_features, in_features, dtype=torch.uint8)
    codes[-1, -1] = 16
    source = nn.Linear(in_features, out_features, bias=False)
    module = _module("nf4", 4, in_features, out_features, group)
    with pytest.raises(ValueError, match="codebook range"):
        module.pack(
            source, scales, zeros, g_idx, s_extra=sinq_scale, codes=codes
        )
    assert not hasattr(module, "qweight")


@pytest.mark.parametrize("device", DEVICES)
def test_sinq_codebook_pack_parity_across_source_devices(device):
    torch.manual_seed(31)
    in_features, out_features, group = 40, 24, 8
    weight = torch.randn(out_features, in_features, dtype=torch.float32) * 0.05
    scales, zeros, g_ids, _ = _metadata(in_features, out_features, group)
    sinq_scale = torch.ones(in_features, dtype=torch.float32)
    results = []
    for source_device in ("cpu", device):
        source = nn.Linear(in_features, out_features, bias=False, device=source_device)
        with torch.no_grad():
            source.weight.copy_(weight.to(source_device))
        module = _module("nf4", 4, in_features, out_features, group).to(device)
        module.pack(
            source, scales, zeros, g_ids, s_extra=sinq_scale
        )
        results.append(
            (module.qweight.cpu(), module.qzeros.cpu(), module.scales.cpu())
        )
    for left, right in zip(results[0], results[1]):
        assert torch.equal(left, right)
