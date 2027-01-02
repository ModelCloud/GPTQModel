# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded scratch for Torch INT8 repack and symmetric group reduction.

``transform_cpu`` used to widen every packed checkpoint word to INT32 and then
materialize full-layer INT16 and INT8 planes.  Symmetric ``forward`` used to
hold a full ``[rows, out_features]`` FP32 group product beside the FP32
accumulator.  These tests pin the chunked repack, the column-tiled group
product and their exact parity with the independent full-plane references.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.torch_int8 import (
    Int8PackedModule,
    TorchInt8Linear,
)


MIB = 1024 * 1024
ZERO_BYTE = 128


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensor storages produced during one call."""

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
            if ptr in self._ignore or ptr in self._refs:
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


def _peak_bytes(fn, ignore=()):
    with _LiveBytesProbe(ignore) as probe:
        out = fn()
    return probe.peak, out


class _CountInt8KernelCalls(TorchDispatchMode):
    """Count ``aten::_weight_int8pack_mm`` launches through one call."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is torch.ops.aten._weight_int8pack_mm.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


def _packed_checkpoint(
    in_features: int,
    out_features: int,
    group_size: int,
    *,
    sym: bool,
    ragged: bool,
    seed: int = 7,
):
    generator = torch.Generator().manual_seed(seed)
    pack_factor = 4
    groups = in_features // group_size
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (in_features // pack_factor, out_features),
        generator=generator,
        dtype=torch.int32,
    )
    if sym:
        # Every packed byte is 128, so the residual offset is exactly zero.
        qzeros = torch.full(
            (groups, (out_features + pack_factor - 1) // pack_factor),
            128 * (1 + (1 << 8) + (1 << 16) + (1 << 24)) - (1 << 32),
            dtype=torch.int32,
        )
    else:
        qzeros = torch.randint(
            -(2**31),
            2**31 - 1,
            (groups, (out_features + pack_factor - 1) // pack_factor),
            generator=generator,
            dtype=torch.int32,
        )
    scales = torch.rand((groups, out_features), generator=generator) * 0.1
    if ragged:
        g_idx = torch.randint(0, groups, (in_features,), generator=generator, dtype=torch.int32)
    else:
        g_idx = (torch.arange(in_features) // group_size).to(torch.int32)
    return {"qweight": qweight, "qzeros": qzeros, "scales": scales, "g_idx": g_idx}


def _reference_runtime_layout(checkpoint, in_features, out_features):
    """Full-plane reference for the group-preserving INT8 runtime layout."""
    shifts = torch.arange(0, 32, 8, dtype=torch.int64)
    qweight = checkpoint["qweight"].to(torch.int64)
    qzeros = checkpoint["qzeros"].to(torch.int64)
    codes = ((qweight[:, None, :] >> shifts[None, :, None]) & 255).reshape(-1, out_features)[:in_features]
    zeros = ((qzeros[:, :, None] >> shifts) & 255).reshape(qzeros.shape[0], -1)[:, :out_features]
    groups = checkpoint["g_idx"].long()
    num_groups = int(checkpoint["scales"].shape[0])
    groups = torch.where(groups < 0, groups + num_groups, groups)
    lengths = tuple(int(count) for count in torch.bincount(groups, minlength=num_groups).tolist())
    perm = torch.argsort(groups, stable=True)
    ordered = codes.index_select(0, perm)
    widths = tuple(0 if length == 0 else ((length + 7) // 8) * 8 for length in lengths)
    offsets = None
    if len(set(widths)) == 1:
        width = widths[0]
        if all(length == width for length in lengths):
            grouped = ordered.reshape(num_groups, width, out_features).permute(0, 2, 1)
        else:
            pieces = []
            start = 0
            for length in lengths:
                piece = ordered[start : start + length]
                start += length
                if length != width:
                    piece = torch.cat(
                        (piece, torch.zeros(width - length, out_features, dtype=piece.dtype)),
                        dim=0,
                    )
                pieces.append(piece)
            grouped = torch.stack(pieces, dim=0).permute(0, 2, 1)
        group_widths = None
    else:
        panels = []
        start = 0
        for length, width in zip(lengths, widths):
            if width == 0:
                continue
            piece = ordered[start : start + length]
            start += length
            if length != width:
                piece = torch.cat(
                    (piece, torch.zeros(width - length, out_features, dtype=piece.dtype)),
                    dim=0,
                )
            panels.append(piece.permute(1, 0).reshape(-1))
        grouped = torch.cat(panels, dim=0)
        element_offsets = [0]
        for width in widths:
            element_offsets.append(element_offsets[-1] + out_features * width)
        offsets = torch.tensor(element_offsets, dtype=torch.int64)
        group_widths = widths
    residual = (grouped - 128).to(torch.int8).contiguous()
    scale = checkpoint["scales"].float().contiguous()
    offset = (128.0 - zeros.float()) * scale
    group_offset = None if bool((offset == 0).all()) else offset.contiguous()
    return {
        "int8_weight_gnk": residual,
        "int8_group_scale": scale,
        "int8_group_offset": group_offset,
        "int8_group_offsets": offsets,
        "int8_input_perm": perm,
        "group_lengths": lengths,
        "group_widths": group_widths,
    }


def _build_checkpoint_module(checkpoint, in_features, out_features, group_size, sym, ragged):
    module = TorchInt8Linear(
        bits=8,
        group_size=group_size,
        sym=sym,
        desc_act=ragged,
        in_features=in_features,
        out_features=out_features,
        bias=False,
    )
    module.load_state_dict(checkpoint, strict=True)
    module.eval()
    return module


@pytest.mark.parametrize("sym", [True, False], ids=["sym", "asym"])
@pytest.mark.parametrize("ragged", [False, True], ids=["uniform", "ragged"])
def test_transform_cpu_repack_peak_is_bounded(sym, ragged):
    """Checkpoint-to-INT8 repack must not widen a whole layer at once."""
    in_features, out_features, group_size = 4096, 2048, 128
    checkpoint = _packed_checkpoint(in_features, out_features, group_size, sym=sym, ragged=ragged)
    module = _build_checkpoint_module(checkpoint, in_features, out_features, group_size, sym, ragged)
    loaded = {name: getattr(module, name).clone() for name in ("qweight", "qzeros", "scales", "g_idx")}
    existing = list(module.buffers()) + list(module.parameters())
    peak, _ = _peak_bytes(lambda: module.transform_cpu(torch.float32), ignore=existing)
    # The old full-plane decode held an INT32 shift plane plus an INT16 cast
    # and then two INT8 planes; these fixtures peaked at 56.2-90.4 MiB.
    # Building ragged panels separately before concatenation took 25-33 MiB.
    # Ordered panels need just the 8 MiB result and bounded decode or verification tiles.
    budget = 24 if ragged else 16
    assert peak <= budget * MIB, f"repack peak {peak / MIB:.2f} MiB exceeds budget"

    reference = _reference_runtime_layout(loaded, in_features, out_features)
    for name, expected in reference.items():
        if name in ("group_lengths", "group_widths"):
            continue
        actual = getattr(module, name, None)
        if expected is None:
            assert actual is None, f"{name} should be absent"
        else:
            assert actual is not None, f"{name} should be present"
            assert actual.dtype == expected.dtype
            assert actual.shape == expected.shape
            assert torch.equal(actual, expected), f"{name} differs from reference"
    assert module._int8_group_lengths == reference["group_lengths"]
    assert getattr(module, "_int8_group_widths", None) == reference["group_widths"]


def _dense_symmetric_module(channels, group_size, out_features, seed=11):
    generator = torch.Generator().manual_seed(seed)
    groups = channels // group_size
    width = ((group_size + 7) // 8) * 8
    codes = torch.randint(-8, 8, (groups, out_features, width), generator=generator).to(torch.int8)
    scale = torch.rand((groups, out_features), generator=generator) * 0.5 + 0.01
    return Int8PackedModule(codes, scale, None, group_lengths=(group_size,) * groups).eval()


def _dense_symmetric_oracle(module, x, bias):
    """Independent FP64 decode and magnitude bound for the stored group codes."""
    xd = x.double()
    total = torch.zeros((xd.shape[0], module.out_features), dtype=torch.float64)
    magnitude = torch.zeros_like(total)
    start = 0
    for group, length in enumerate(module.group_lengths):
        codes = module.int8_weight_gnk[group, :, :length].double()
        decoded = codes * module.int8_group_scale[group].double().unsqueeze(-1)
        piece = xd[:, start : start + length]
        start += length
        total = total + piece @ decoded.t()
        magnitude = magnitude + piece.abs() @ decoded.abs().t()
    if bias is not None:
        total = total + bias.double()
        magnitude = magnitude + bias.abs().double()
    return total, magnitude


def _assert_oracle_close(actual, expected, magnitude):
    bound = (
        0.5 * torch.finfo(actual.dtype).eps * expected.abs() + 8 * torch.finfo(torch.float32).eps * magnitude + 1e-6
    )
    excess = (actual.double() - expected).abs() - bound
    assert int((excess > 0).sum()) == 0, (
        f"{actual.dtype}: max excess {excess.max().item():.3e}, "
        f"max error {(actual.double() - expected).abs().max().item():.3e}"
    )


def test_symmetric_group_product_peak_is_bounded(monkeypatch):
    """A large prefill must not hold a full FP32 group product beside output."""
    channels, group_size, out_features = 512, 128, 4096
    rows = 2048
    module = _dense_symmetric_module(channels, group_size, out_features)
    x = torch.randn(rows, channels, dtype=torch.float16)
    bias = torch.randn(out_features, dtype=torch.float16)
    with torch.inference_mode():
        module(x[:1], bias=bias)
    ignore = list(module.buffers()) + [x, bias]
    peak, out = _peak_bytes(lambda: module(x, bias=bias), ignore=ignore)
    # FP32 output (32 MiB) + one bounded 16 MiB column tile + FP16 result cast
    # (16 MiB) is 49 MiB; the old full group product peaked at 65 MiB.
    assert peak <= 56 * MIB, f"forward peak {peak / MIB:.2f} MiB exceeds budget"
    assert out.dtype is torch.float16 and out.shape == (rows, out_features)

    expected, magnitude = _dense_symmetric_oracle(module, x, bias)
    _assert_oracle_close(out, expected, magnitude)

    # The chunked path must be bitwise identical to the single-call formula.
    monkeypatch.setattr(
        "gptqmodel.nn_modules.qlinear.torch_int8._INT8_GROUP_PRODUCT_BYTES",
        1 << 40,
        raising=False,
    )
    with torch.inference_mode():
        unchunked = module(x, bias=bias)
    monkeypatch.undo()
    assert torch.equal(out, unchunked)


@pytest.mark.parametrize("out_features", [1, 7, 17])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_column_tiles_handle_odd_output_widths(monkeypatch, out_features, dtype):
    """Forced one-column tiles must match the full product and FP64 oracle."""
    channels, group_size = 256, 128
    module = _dense_symmetric_module(channels, group_size, out_features)
    x = torch.randn(5, channels, dtype=dtype)
    bias = torch.randn(out_features, dtype=dtype)
    monkeypatch.setattr(
        "gptqmodel.nn_modules.qlinear.torch_int8._INT8_GROUP_PRODUCT_BYTES",
        1,
        raising=False,
    )
    with torch.inference_mode():
        with _CountInt8KernelCalls() as calls:
            tiled = module(x, bias=bias)
        repeated = module(x, bias=bias)
    # Two groups each split into one-column tiles; a full product launches two
    # kernels total, so this asserts the column-tiling branch actually ran.
    assert calls.count >= 2 * out_features, calls.count
    assert torch.equal(tiled, repeated)
    expected, magnitude = _dense_symmetric_oracle(module, x, bias)
    _assert_oracle_close(tiled, expected, magnitude)

    monkeypatch.setattr(
        "gptqmodel.nn_modules.qlinear.torch_int8._INT8_GROUP_PRODUCT_BYTES",
        1 << 40,
        raising=False,
    )
    with torch.inference_mode():
        full = module(x, bias=bias)
    assert torch.equal(tiled, full)


@pytest.mark.parametrize("ragged", [False, True])
def test_int8_checkpoint_inverse_peak(ragged):
    checkpoint = _packed_checkpoint(1024, 512, 128, sym=True, ragged=ragged)
    module = _build_checkpoint_module(checkpoint, 1024, 512, 128, True, ragged)
    module.transform_cpu(torch.float32)
    expected = checkpoint["qweight"]
    peak, actual = _peak_bytes(
        lambda: module._rebuild_checkpoint_qweight((expected.shape, expected.dtype)),
        ignore=module.buffers(),
    )
    assert torch.equal(actual, expected)
    # Final words, signed rows and one widened lane, plus small permutation metadata.
    assert peak <= 3 * expected.nbytes + 65536, peak


@pytest.mark.parametrize("ragged", [False, True])
def test_int8_source_decode_bounds_affine_scratch(monkeypatch, ragged):
    k, n = 1024, 512
    checkpoint = _packed_checkpoint(k, n, 128, sym=False, ragged=ragged)
    module = _build_checkpoint_module(checkpoint, k, n, 128, False, ragged)
    # Force multiple tiles and a shorter final chunk.
    monkeypatch.setattr("gptqmodel.nn_modules.qlinear.torch_int8._INT8_TRANSFORM_CHUNK_BYTES", 200 * n * 4)
    peak, actual = _peak_bytes(module._dequantize_gptq_source_weight, ignore=module.buffers())
    shifts = torch.arange(0, 32, 8)
    codes = ((module.qweight[:, None, :] >> shifts[:, None]) & 255).reshape(k, n)
    zeros = ((module.qzeros[..., None] >> shifts) & 255).reshape(-1, n)
    groups = module.g_idx.long()
    expected = module.scales.float()[groups] * (codes - zeros[groups])
    assert torch.equal(actual, expected)
    assert peak < 2 * actual.nbytes, peak


@pytest.mark.parametrize("sym", [False, True])
def test_int8_dense_export_uses_one_fp32_plane(sym):
    from gptqmodel.nn_modules.qlinear.torch_int8 import _dequantize_group_layout

    generator = torch.Generator().manual_seed(2)
    codes = torch.randint(-128, 128, (8, 512, 128), dtype=torch.int8, generator=generator)
    scales = torch.rand(8, 512, generator=generator)
    offsets = None if sym else torch.rand(8, 512, generator=generator)
    expected = codes.float() * scales.unsqueeze(-1)
    if offsets is not None:
        expected += offsets.unsqueeze(-1)
    expected = expected.permute(0, 2, 1).reshape(1024, 512)

    def decode():
        return _dequantize_group_layout(
            int8_weight=codes, group_scale=scales, group_offset=offsets,
            input_perm=None, group_lengths=None, in_features=1024,
        )

    inputs = [codes, scales] if sym else [codes, scales, offsets]
    peak, actual = _peak_bytes(decode, ignore=inputs)
    assert torch.equal(actual, expected)
    assert actual.is_contiguous()
    assert peak <= expected.nbytes, peak


@pytest.mark.parametrize("sym", [True, False])
def test_int8_flat_export_streams_ragged_panels(sym):
    from gptqmodel.nn_modules.qlinear.torch_int8 import _dequantize_group_layout

    generator = torch.Generator().manual_seed(23)
    lengths = (121, 0, 57, 91) * 8
    widths = (128, 0, 64, 96) * 8
    outputs = 512
    ends = torch.tensor((0, *widths)).cumsum(0) * outputs
    codes = torch.randint(-128, 128, (sum(widths) * outputs,), dtype=torch.int8, generator=generator)
    scales = torch.rand(len(widths), outputs, generator=generator)
    offsets = None if sym else torch.rand(len(widths), outputs, generator=generator)
    pieces = []
    for group, length in enumerate(lengths):
        panel = codes[ends[group]:ends[group + 1]].view(outputs, widths[group])
        values = panel.T[:length].float() * scales[group]
        pieces.append(values if sym else values + offsets[group])
    expected = torch.cat(pieces)

    def decode():
        return _dequantize_group_layout(
            int8_weight=codes, group_scale=scales, group_offset=offsets,
            input_perm=None, group_lengths=lengths, in_features=sum(lengths),
            group_offsets=ends, group_widths=widths, out_features=outputs,
        )

    inputs = [codes, scales, ends] if sym else [codes, scales, ends, offsets]
    peak, actual = _peak_bytes(decode, ignore=inputs)
    assert torch.equal(actual, expected)
    assert actual.is_contiguous()
    assert peak <= expected.nbytes + 2 * max(lengths) * outputs * 4, peak
