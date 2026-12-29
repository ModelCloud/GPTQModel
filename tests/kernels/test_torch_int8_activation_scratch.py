# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded activation scratch for the portable CPU Torch INT8 forward.

The forward used to materialize a full FP32 activation plane, stack padded
group copies, allocate a second FP32 output plane for the bias epilogue, and
decode an asymmetric group into its own full output before accumulating it.
Large prefill batches therefore held several full-width planes at once.  These
tests pin the bounded per-group scratch, the small-batch single-cast path,
empty and ragged boundaries, and the FP64 oracle over the dispatch domain.
"""

from __future__ import annotations

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.nn_modules.qlinear.torch_int8 import Int8PackedModule


MIB = 1024 * 1024


def _peak_cpu_bytes(fn):
    """Return peak live CPU tensor bytes recorded during one call and its output."""
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        out = fn()
    live = 0
    peak = 0
    for event in prof.events():
        delta = getattr(event, "self_cpu_memory_usage", 0) or 0
        live += delta
        if live > peak:
            peak = live
    return peak, out


def _dense_module(lengths, width, out_features, *, asym=False, perm=None, seed=1234):
    generator = torch.Generator().manual_seed(seed)
    groups = len(lengths)
    codes = torch.randint(
        -8, 8, (groups, out_features, width), generator=generator
    ).to(torch.int8)
    scale = torch.rand((groups, out_features), generator=generator) * 0.5 + 0.01
    offset = scale * 37.0 if asym else None
    return Int8PackedModule(
        codes, scale, offset, input_perm=perm, group_lengths=tuple(lengths)
    ).eval()


def _flat_module(lengths, widths, out_features, *, asym=False, perm=None, seed=1234):
    generator = torch.Generator().manual_seed(seed)
    groups = len(lengths)
    panels = []
    offsets = [0]
    for width in widths:
        if width:
            panels.append(
                torch.randint(
                    -8, 8, (out_features, width), generator=generator
                ).to(torch.int8).reshape(-1)
            )
        offsets.append(offsets[-1] + out_features * width)
    flat = torch.cat(panels) if panels else torch.empty(0, dtype=torch.int8)
    scale = torch.rand((groups, out_features), generator=generator) * 0.5 + 0.01
    offset = scale * 37.0 if asym else None
    return Int8PackedModule(
        flat,
        scale,
        offset,
        input_perm=perm,
        group_lengths=tuple(lengths),
        group_offsets=torch.tensor(offsets),
        group_widths=tuple(widths),
        out_features=out_features,
    ).eval()


def _oracle(module, x, bias=None):
    """Independent FP64 decode and magnitude bound of the stored group codes."""
    perm = module.int8_input_perm
    ordered = x.double() if perm is None else x.double().index_select(-1, perm)
    total = torch.zeros((ordered.shape[0], module.out_features), dtype=torch.float64)
    magnitude = torch.zeros_like(total)
    start = 0
    if module._group_plan is None:
        groups = int(module.int8_weight_gnk.shape[0])
        width = int(module.int8_weight_gnk.shape[-1])
        lengths = module.group_lengths or (module.source_group_width,) * groups
        for group, length in enumerate(lengths):
            if length == 0:
                continue
            codes = module.int8_weight_gnk[group, :, :length].double()
            scale = module.int8_group_scale[group].double()
            piece = ordered[:, start:start + length]
            start += length
            decoded = codes * scale.unsqueeze(-1)
            if module.int8_group_offset is not None:
                decoded = decoded + module.int8_group_offset[group].double().unsqueeze(-1)
            total = total + piece @ decoded.t()
            magnitude = magnitude + piece.abs() @ decoded.abs().t()
    else:
        for group, start, length, width, begin in module._group_plan:
            panel = module.int8_weight_gnk[
                begin:begin + module.out_features * width
            ].view(module.out_features, width)
            codes = panel[:, :length].double()
            scale = module.int8_group_scale[group].double()
            piece = ordered[:, start:start + length]
            decoded = codes * scale.unsqueeze(-1)
            if module.int8_group_offset is not None:
                decoded = decoded + module.int8_group_offset[group].double().unsqueeze(-1)
            total = total + piece @ decoded.t()
            magnitude = magnitude + piece.abs() @ decoded.abs().t()
    if bias is not None:
        total = total + bias.double()
        magnitude = magnitude + bias.abs().double()
    return total, magnitude


def _assert_oracle_close(actual, expected, magnitude):
    bound = (
        0.5 * torch.finfo(actual.dtype).eps * expected.abs()
        + 8 * torch.finfo(torch.float32).eps * magnitude
        + 1e-6
    )
    excess = (actual.double() - expected).abs() - bound
    assert int((excess > 0).sum()) == 0, (
        f"{actual.dtype}: max excess {excess.max().item():.3e}, "
        f"max error {(actual.double() - expected).abs().max().item():.3e}"
    )


def _input_for_module(module, rows, dtype, seed=99):
    generator = torch.Generator().manual_seed(seed)
    if module.group_lengths is not None:
        channels = sum(module.group_lengths)
    elif module._group_plan is not None:
        channels = sum(entry[2] for entry in module._group_plan)
    else:
        channels = int(module.int8_weight_gnk.shape[0]) * int(module.source_group_width)
    return torch.randn((rows, channels), generator=generator).to(dtype)


@pytest.mark.parametrize("layout", ["dense", "ragged_dense", "flat"])
@pytest.mark.parametrize("asym", [False, True])
def test_large_batch_activation_scratch_is_bounded(layout, asym):
    """Prefill must not hold a full FP32 activation plus padded group copies."""
    rows, channels, out_features = 1024, 4096, 1024
    if layout == "dense":
        lengths = (128,) * (channels // 128)
        module = _dense_module(lengths, 128, out_features, asym=asym)
    elif layout == "ragged_dense":
        lengths = [127, 129] + [128] * (channels // 128 - 2)
        lengths[-1] += channels - sum(lengths)
        module = _dense_module(tuple(lengths), 136, out_features, asym=asym)
    else:
        lengths = [127, 129] + [128] * (channels // 128 - 2)
        lengths[-1] += channels - sum(lengths)
        widths = tuple(((length + 7) // 8) * 8 for length in lengths)
        module = _flat_module(tuple(lengths), widths, out_features, asym=asym)
    dtype = torch.float16
    x = _input_for_module(module, rows, dtype)
    bias = torch.randn(out_features, generator=torch.Generator().manual_seed(7)).to(dtype)
    # Warm the kernel outside the measured call.
    with torch.inference_mode():
        module(x[:1], bias=bias)
    peak, output = _peak_cpu_bytes(lambda: module(x, bias=bias))
    assert output.dtype is dtype
    # Two FP32 output planes (accumulator + one group product) plus one
    # activation group is the streaming budget; the old path held the full
    # activation plane, a padded stack and a bias copy on top of both outputs.
    output_bytes = rows * out_features * 4
    budget = 2 * output_bytes + 8 * MIB
    assert peak <= budget, f"{layout} asym={asym}: peak {peak} exceeds {budget}"
    expected, magnitude = _oracle(module, x, bias)
    _assert_oracle_close(output, expected, magnitude)


@pytest.mark.parametrize("layout", ["dense", "ragged_dense", "flat"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("asym", [False, True])
@pytest.mark.parametrize(
    "perm_kind", ["none", "identity", "reversed"]
)
def test_streaming_and_small_batch_match_fp64_oracle(layout, dtype, asym, perm_kind):
    """The large-batch streaming path and small-batch cast path both match FP64."""
    channels, out_features = 256, 24
    if layout == "dense":
        lengths = (128, 128)
        width = 128
    elif layout == "ragged_dense":
        lengths = (127, 129)
        width = 136
    else:
        lengths = (127, 129)
        widths = (128, 136)
    if perm_kind == "none":
        perm = None
    elif perm_kind == "identity":
        perm = torch.arange(channels, dtype=torch.int64)
    else:
        perm = torch.arange(channels - 1, -1, -1, dtype=torch.int64)
    if layout == "flat":
        module = _flat_module(lengths, widths, out_features, asym=asym, perm=perm)
    else:
        module = _dense_module(lengths, width, out_features, asym=asym, perm=perm)
    bias = torch.randn(out_features, generator=torch.Generator().manual_seed(31))
    # 512 * 256 * 4 = 512 KiB > the 256 KiB small-batch budget, so this row
    # count exercises the streaming path; 2 rows exercises the single cast.
    for rows in (2, 512):
        x = _input_for_module(module, rows, dtype, seed=99 + rows)
        with torch.inference_mode():
            first = module(x, bias=bias)
            repeated = module(x, bias=bias)
        assert first.dtype is dtype
        assert first.shape == (rows, out_features)
        assert torch.equal(first, repeated), "repeated forwards must be bitwise identical"
        expected, magnitude = _oracle(module, x, bias)
        _assert_oracle_close(first, expected, magnitude)


def test_edge_shapes_empty_groups_and_batches():
    """Empty rows, zero output columns, empty groups and N-D inputs stay valid."""
    channels, out_features = 24, 7
    lengths = (0, 16, 0, 8)
    widths = (0, 16, 0, 8)
    perm = torch.arange(channels, dtype=torch.int64).flip(0)
    module = _flat_module(lengths, widths, out_features, asym=True, perm=perm)
    bias = torch.randn(out_features, generator=torch.Generator().manual_seed(5))

    with torch.inference_mode():
        empty_rows = module(torch.empty((0, channels)), bias=bias)
        assert empty_rows.shape == (0, out_features)
        assert empty_rows.dtype is torch.float32

        # 3-D and 1-D activations keep their leading/trailing output shape.
        x3 = _input_for_module(module, 2, torch.float32).reshape(2, 1, channels)
        x3 = x3.repeat(1, 3, 1)
        out3 = module(x3, bias=bias)
        assert out3.shape == (2, 3, out_features)
        expected3, magnitude3 = _oracle(module, x3.reshape(-1, channels), bias)
        _assert_oracle_close(
            out3,
            expected3.reshape(2, 3, out_features),
            magnitude3.reshape(2, 3, out_features),
        )
        x1 = _input_for_module(module, 1, torch.float32)[0]
        out1 = module(x1, bias=bias)
        assert out1.shape == (out_features,)
        expected1, magnitude1 = _oracle(module, x1.unsqueeze(0), bias)
        _assert_oracle_close(out1.unsqueeze(0), expected1, magnitude1)

    empty_output = _dense_module((16,), 16, 0, asym=False)
    with torch.inference_mode():
        zero_cols = empty_output(torch.randn(3, 16))
    assert zero_cols.shape == (3, 0)
    assert zero_cols.dtype is torch.float32

    dense_empty = _dense_module((0, 16, 0), 16, out_features, asym=False)
    x_dense = _input_for_module(dense_empty, 3, torch.float32)
    with torch.inference_mode():
        dense_out = dense_empty(x_dense, bias=bias)
    assert dense_out.shape == (3, out_features)
    expected, magnitude = _oracle(dense_empty, x_dense, bias)
    _assert_oracle_close(dense_out, expected, magnitude)


@pytest.mark.parametrize(
    "dtype,autocast_dtype",
    [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float16)],
)
def test_asymmetric_streaming_ignores_outer_autocast(dtype, autocast_dtype):
    """Streaming asymmetric decode still rounds once at the output dtype."""
    module = _flat_module(
        (127, 129), (128, 136), 8, asym=True, perm=torch.arange(256).flip(0)
    )
    x = _input_for_module(module, 512, dtype)
    bias = torch.randn(8, generator=torch.Generator().manual_seed(13)).to(dtype)
    expected, magnitude = _oracle(module, x, bias)
    with torch.inference_mode():
        normal = module(x, bias=bias)
        with torch.autocast("cpu", dtype=autocast_dtype):
            under_autocast = module(x, bias=bias)
    assert not torch.is_autocast_enabled("cpu")
    assert normal.dtype is dtype
    assert under_autocast.dtype is dtype
    assert torch.equal(normal, under_autocast)
    _assert_oracle_close(normal, expected, magnitude)
