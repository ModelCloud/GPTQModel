# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MACaQ Torch-path scratch bounds.

Decoding MXFP4 weights through int64 low/high planes and dequantizing a full
activation matrix through several FP32 planes made a 4096-wide layer allocate
hundreds of MiB of transient scratch.  These tests pin the bounded row-tiled
working set and compare the results with independent direct-formula oracles.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.quantization import macaq as macaq_core


MIB = 1024 * 1024


@pytest.fixture(params=["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def device(request):
    return torch.device(request.param)


class _LiveBytesProbe(TorchDispatchMode):
    """Track the peak live bytes of tensors produced by Torch ops.

    Weak references avoid extending any tensor lifetime, so a temporary that
    is released before the next operation stops counting immediately.  Storages
    owned by caller inputs are excluded so existing operands are not mistaken
    for fresh scratch.
    """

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
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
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


def _peak_mib(fn, *inputs):
    probe = _LiveBytesProbe(inputs)
    with probe:
        result = fn()
    return probe.peak / MIB, result


def _bit_equal(actual, expected):
    """Compare floating tensors bit for bit, including signed zero and NaN."""

    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    int_dtype = torch.int16 if actual.element_size() == 2 else torch.int32
    return torch.equal(
        actual.contiguous().view(int_dtype),
        expected.contiguous().view(int_dtype),
    )


def _decode_oracle(packed, scales, in_features, dtype):
    """Independent direct-formula decode of packed MXFP4 bytes."""

    out_features = packed.shape[0]
    groups = in_features // macaq_core.MXFP4_BLOCK
    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    code = torch.stack((lo, hi), dim=-1).reshape(
        out_features, packed.shape[1] * 2
    )[:, :in_features]
    magnitude = torch.tensor(
        macaq_core.E2M1_MAGNITUDE_VALUES,
        dtype=torch.float32,
        device=packed.device,
    )[(code & 7).long()]
    sign = torch.where((code & 8) != 0, -1.0, 1.0)
    values = (sign * magnitude).reshape(
        out_features, groups, macaq_core.MXFP4_BLOCK
    )
    scale_bytes = scales.view(torch.uint8)[:out_features, :groups].to(torch.float32)
    scale = torch.where(
        scale_bytes == 255.0,
        torch.full_like(scale_bytes, float("nan")),
        torch.pow(2.0, scale_bytes - 127.0),
    )
    if dtype == torch.float64:
        values = values.to(dtype)
    values = values * scale.unsqueeze(-1)
    return values.reshape(out_features, in_features).to(dtype)


def _activation_oracle(x, pre_scale, bh):
    """Independent direct-formula W4A4 activation quantization."""

    k = x.shape[-1]
    work = x.float()
    if pre_scale is not None:
        work = work * pre_scale.float()
    work = work.to(torch.bfloat16).float()
    if bh is not None:
        block = bh.shape[0]
        work = (work.reshape(-1, k // block, block) @ bh.float()).reshape_as(work)
        work = work.to(torch.bfloat16).float()
    groups = k // macaq_core.MXFP4_BLOCK
    grouped = work.reshape(-1, groups, macaq_core.MXFP4_BLOCK)
    amax = grouped.abs().amax(dim=-1, keepdim=True)
    amax = torch.where(amax == 0, torch.full_like(amax, 1e-12), amax)
    log2_scale = torch.floor(torch.log2(amax)) - 2.0
    finite = torch.isfinite(log2_scale)
    log2_scale = torch.where(
        finite, log2_scale.clamp(-127.0, 127.0), log2_scale
    )
    scale = torch.where(
        finite, torch.pow(2.0, log2_scale), torch.full_like(log2_scale, float("nan"))
    )
    normalized = grouped / scale
    code = torch.zeros_like(normalized, dtype=torch.uint8)
    for threshold in (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0):
        code += (normalized.abs() >= threshold).to(torch.uint8)
    grid = torch.tensor(
        macaq_core.E2M1_MAGNITUDE_VALUES, dtype=torch.float32, device=work.device
    )
    sign = torch.where(grouped < 0, -1.0, 1.0)
    values = sign * grid[code.long()] * scale
    # Code zero is stored as the shared signed-grid zero level (+0), then
    # multiplied by the decoded block scale (which may be NaN).
    values = torch.where(code == 0, torch.zeros_like(values) * scale, values)
    return values.reshape(-1, k).to(x.dtype)


def test_dequantize_mxfp4_bounds_scratch_and_matches_oracle(device):
    out_features, in_features = 2048, 4096
    generator = torch.Generator(device="cpu").manual_seed(20261228)
    packed = torch.randint(
        0, 256, (out_features, in_features // 2), dtype=torch.uint8, generator=generator
    ).to(device)
    scales = torch.randint(
        100, 155, (out_features, in_features // 32), dtype=torch.uint8, generator=generator
    ).to(device)
    scales[0, 0] = 255

    peak, actual = _peak_mib(
        lambda: macaq_core.dequantize_mxfp4(
            packed, scales, in_features, dtype=torch.bfloat16
        ),
        packed,
        scales,
    )
    assert actual.shape == (out_features, in_features)
    assert actual.dtype == torch.bfloat16
    assert peak <= 80, f"dequantize_mxfp4 peak {peak:.1f} MiB exceeds 80 MiB"
    expected = _decode_oracle(
        packed[:8], scales[:8], in_features, torch.bfloat16
    )
    assert _bit_equal(actual[:8], expected)


def test_activation_quantization_bounds_scratch_and_matches_oracle(device):
    rows, in_features = 2048, 4096
    generator = torch.Generator(device="cpu").manual_seed(20261228)
    x = torch.randn(rows, in_features, dtype=torch.bfloat16, generator=generator).to(device)
    original = x.clone()
    pre_scale = (
        torch.rand(in_features, dtype=torch.bfloat16, generator=generator) + 0.5
    ).to(device)
    bh = macaq_core.make_hadamard(32, device=device, dtype=torch.bfloat16)

    peak, actual = _peak_mib(
        lambda: macaq_core.macaq_quantize_activations(x, pre_scale, bh),
        x,
        pre_scale,
        bh,
    )
    assert actual.shape == (rows, in_features)
    assert actual.dtype == torch.bfloat16
    assert peak <= 112, f"activation quantization peak {peak:.1f} MiB exceeds 112 MiB"
    assert _bit_equal(x, original), "activation quantization mutated its input"
    expected = _activation_oracle(x[:1], pre_scale, bh)
    assert _bit_equal(actual[:1], expected)


def test_torch_forward_bounds_decode_and_activation_scratch(device):
    in_features, out_features = 4096, 2048
    generator = torch.Generator(device="cpu").manual_seed(20261228)
    layer = MacaqLinear(
        bits=4,
        group_size=32,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        activation_precision="w4a4",
        rotation="hadamard",
        pre_mode="balance",
        dtype=torch.bfloat16,
        backend="macaq_torch",
    ).to(device)
    with torch.no_grad():
        layer.W_packed.copy_(
            torch.randint(
                0, 256, layer.W_packed.shape, dtype=torch.uint8, generator=generator
            )
        )
        layer.W_scales.fill_(122)
        layer.pre_scale.copy_(
            torch.rand(in_features, generator=generator) + 0.5
        )
        layer.BH.copy_(macaq_core.make_hadamard(32, device=device, dtype=torch.bfloat16))
        layer.bias.copy_(torch.randn(out_features, generator=generator) * 0.1)
    layer.post_init()
    layer.eval()
    x = torch.randn(128, in_features, dtype=torch.bfloat16, generator=generator).to(device)

    with torch.inference_mode():
        peak, actual = _peak_mib(
            lambda: layer(x),
            x,
            layer.W_packed,
            layer.W_scales,
            layer.pre_scale,
            layer.BH,
            layer.bias,
        )
    assert actual.shape == (128, out_features)
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    assert peak <= 96, f"Torch fallback forward peak {peak:.1f} MiB exceeds 96 MiB"


def test_signed_index_can_skip_the_full_scale_plane():
    weight = torch.randn(32, 64, generator=torch.Generator().manual_seed(7))
    full = macaq_core.mxfp4_rtn_signed_index(weight, 32)
    compact = macaq_core.mxfp4_rtn_signed_index(
        weight, 32, return_scale_element=False
    )
    assert compact[2] is None
    assert torch.equal(full[0], compact[0])
    assert torch.equal(full[1], compact[1])
