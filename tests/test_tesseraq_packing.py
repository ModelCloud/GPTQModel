# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent byte oracles for explicit-code GPTQ packing."""

import math

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import FORMAT, GPTQConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model import pack_module


pytestmark = [pytest.mark.cpu]


def _word_stream(values: torch.Tensor, bits: int, word_bits: int = 32) -> torch.Tensor:
    """Pack each row's low-bit stream into signed words with Python integers."""

    rows = []
    for row in values.cpu().tolist():
        stream = sum((int(value) & ((1 << bits) - 1)) << (i * bits) for i, value in enumerate(row))
        words = []
        for i in range(math.ceil(len(row) * bits / word_bits)):
            word = (stream >> (i * word_bits)) & ((1 << word_bits) - 1)
            words.append(word - (1 << word_bits) if word >> (word_bits - 1) else word)
        rows.append(words)
    return torch.tensor(rows, dtype={8: torch.int8, 16: torch.int16, 32: torch.int32}[word_bits])


def _pack_continuous_3bit(values: torch.Tensor) -> torch.Tensor:
    """Pack 32-bit words with the legacy 10 | 1 | 10 | 1 | 10 GPTQ layout."""

    assert values.shape[1] % 32 == 0
    rows = []
    for row in values.cpu().tolist():
        words = []
        for start in range(0, len(row), 32):
            x = [int(value) & 0x7 for value in row[start:start + 32]]
            a = sum(x[j] << (3 * j) for j in range(10)) | (x[10] << 30)
            b = (
                ((x[10] >> 2) & 0x1)
                | sum(x[11 + j] << (1 + 3 * j) for j in range(10))
                | ((x[21] & 0x1) << 31)
            )
            c = (
                ((x[21] >> 1) & 0x3)
                | sum(x[22 + j] << (2 + 3 * j) for j in range(10))
            )
            for word in (a, b, c):
                word &= 0xFFFFFFFF
                words.append(word - (1 << 32) if word >> 31 else word)
        rows.append(words)
    return torch.tensor(rows, dtype=torch.int32)


def _oracle_words(values: torch.Tensor, bits: int, planar: bool) -> torch.Tensor:
    """Independent logical-code -> packed-word oracle for every GPTQ layout."""

    if bits == 3 and not planar:
        return _pack_continuous_3bit(values)
    if planar and bits in (3, 5, 6, 7):
        widths = {
            3: (2, 1),
            5: (4, 1),
            6: (4, 2),
            7: (4, 2, 1),
        }[bits]
        blocks = []
        for start in range(0, values.shape[1], 32):
            offset = 0
            for width in widths:
                plane = (values[:, start:start + 32] >> offset) & ((1 << width) - 1)
                blocks.append(_word_stream(plane, width))
                offset += width
        return torch.cat(blocks, dim=1)
    return _word_stream(values, bits)


def _bytes_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.dtype != expected.dtype or actual.shape != expected.shape:
        return False
    if actual.dtype == torch.float16:
        return torch.equal(
            actual.contiguous().view(torch.int16),
            expected.contiguous().view(torch.int16),
        )
    return torch.equal(actual, expected)


def _module(
    bits: int,
    in_features: int,
    out_features: int,
    group_size: int,
    *,
    fmt: FORMAT,
    bias: bool = True,
    pack_dtype: torch.dtype = torch.int32,
    register_buffers: bool = False,
) -> TorchLinear:
    return TorchLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        pack_dtype=pack_dtype,
        format=fmt,
        register_buffers=register_buffers,
        compile=False,
    )


def _linear(
    in_features: int,
    out_features: int,
    *,
    bias: bool = True,
    weight: torch.Tensor | None = None,
) -> nn.Linear:
    linear = nn.Linear(in_features, out_features, bias=bias, dtype=torch.float32)
    with torch.no_grad():
        if weight is not None:
            linear.weight.copy_(weight)
        else:
            linear.weight.copy_(
                torch.linspace(-1.0, 1.0, in_features * out_features).reshape(
                    out_features, in_features
                )
            )
        if linear.bias is not None:
            linear.bias.copy_(torch.linspace(-0.5, 0.5, out_features))
    return linear


def _weight_from_codes(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    g_idx: torch.Tensor,
) -> torch.Tensor:
    # Independent reconstruction of the logical grid, never calling a packer.
    scale_cols = scales.float()[:, g_idx.long()]
    zero_cols = zeros.float()[:, g_idx.long()]
    return scale_cols * (codes.float() - zero_cols)


def _logical_inputs(
    bits: int,
    in_features: int,
    out_features: int,
    group_size: int,
    *,
    scale_dtype: torch.dtype = torch.float16,
):
    maxq = (1 << bits) - 1
    group = in_features if group_size == -1 else group_size
    groups = (in_features + group - 1) // group
    g_idx = torch.arange(in_features, dtype=torch.int32) // group

    codes = torch.arange(
        out_features * in_features, dtype=torch.int32
    ).reshape(out_features, in_features)
    codes = codes % (maxq + 1)
    if out_features > 0:
        codes[0].zero_()
    if out_features > 1:
        codes[1].fill_(maxq)
    if out_features > 2:
        codes[2].fill_(maxq // 2)

    scales = (
        (torch.arange(out_features * groups).reshape(out_features, groups) % 7 + 1)
        .to(scale_dtype)
        / 8
    )
    zeros = (
        torch.arange(out_features * groups).reshape(out_features, groups) % (maxq + 1)
    ).to(torch.int32)
    return codes, scales, zeros, g_idx


def _assert_matches_oracle(module: TorchLinear, codes, scales, zeros, g_idx, *, linear_bias=None):
    planar = bool(module.planar)
    expected_qweight = _oracle_words(codes.long(), module.bits, planar).T.contiguous()
    expected_qzeros = _oracle_words(zeros.T.long(), module.bits, planar)
    expected_scales = scales.T.to(torch.float16)
    assert _bytes_equal(module.qweight, expected_qweight)
    assert _bytes_equal(module.qzeros, expected_qzeros)
    assert _bytes_equal(module.scales, expected_scales)
    assert torch.equal(module.g_idx, g_idx)
    if linear_bias is not None:
        assert torch.equal(module.bias, linear_bias)


@pytest.mark.parametrize(
    ("bits", "fmt", "in_features", "out_features", "group_size"),
    [
        (2, FORMAT.GPTQ_V2, 64, 32, 32),
        (3, FORMAT.GPTQ_V2, 64, 32, 32),
        (3, FORMAT.GPTQ_P, 64, 32, 32),
        (4, FORMAT.GPTQ_V2, 64, 32, 32),
        (5, FORMAT.GPTQ_P, 64, 32, 32),
        (6, FORMAT.GPTQ_P, 64, 32, 32),
        (7, FORMAT.GPTQ_P, 64, 32, 32),
        (8, FORMAT.GPTQ_V2, 64, 32, -1),
        # A 32-aligned layer with a trailing partial group on the block path.
        (4, FORMAT.GPTQ_V2, 96, 32, 64),
        # A partial trailing group and a non-32-aligned output width.
        (4, FORMAT.GPTQ_V2, 63, 19, 32),
        (4, FORMAT.GPTQ_V2, 64, 32, -1),
    ],
)
def test_pack_with_codes_matches_independent_oracle(
    bits, fmt, in_features, out_features, group_size
):
    codes, scales, zeros, g_idx = _logical_inputs(
        bits, in_features, out_features, group_size
    )
    # Deliberately unrelated source weight: explicit codes must not be re-derived.
    linear = _linear(in_features, out_features, bias=True)
    with torch.no_grad():
        linear.weight.fill_(float("nan"))

    module = _module(
        bits, in_features, out_features, group_size, fmt=fmt, bias=True
    )
    module.pack_with_codes(
        linear,
        scales=scales,
        zeros=zeros,
        g_idx=g_idx.to(torch.int64),
        codes=codes,
    )

    assert module.g_idx.dtype == torch.int32
    _assert_matches_oracle(
        module, codes, scales, zeros, g_idx, linear_bias=linear.bias
    )
    assert module.qzero_format() == 2


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_pack_with_codes_partial_words_and_tail_group(bits):
    in_features, out_features, group_size = 63, 19, 32
    codes, scales, zeros, g_idx = _logical_inputs(
        bits, in_features, out_features, group_size
    )
    # Explicitly exercise a trailing partial group and constant groups.
    assert int(g_idx[-1]) == math.ceil(in_features / group_size) - 1
    scales[0].fill_(torch.tensor(0.5, dtype=torch.float16))
    zeros[0].zero_()
    zeros[1].fill_((1 << bits) - 1)

    linear = _linear(in_features, out_features, bias=False)
    module = _module(
        bits, in_features, out_features, group_size, fmt=FORMAT.GPTQ_V2, bias=False
    )
    module.pack_with_codes(
        linear,
        scales=scales,
        zeros=zeros,
        g_idx=g_idx,
        codes=codes,
    )
    _assert_matches_oracle(module, codes, scales, zeros, g_idx)


@pytest.mark.parametrize(
    ("bits", "fmt", "in_features", "out_features", "group_size"),
    [
        (2, FORMAT.GPTQ_V2, 63, 19, 32),
        (4, FORMAT.GPTQ_V2, 63, 19, 32),
        (8, FORMAT.GPTQ_V2, 63, 19, 32),
        (4, FORMAT.GPTQ_V2, 64, 32, 32),
        (3, FORMAT.GPTQ_V2, 64, 32, 32),
        (3, FORMAT.GPTQ_P, 64, 32, 32),
        (5, FORMAT.GPTQ_P, 64, 32, 32),
        (6, FORMAT.GPTQ_P, 64, 32, 32),
        (7, FORMAT.GPTQ_P, 64, 32, 32),
    ],
)
def test_pack_with_codes_matches_default_packer_bytes(
    bits, fmt, in_features, out_features, group_size
):
    maxq = (1 << bits) - 1
    group = in_features if group_size == -1 else group_size
    groups = (in_features + group - 1) // group
    g_idx = torch.arange(in_features, dtype=torch.int32) // group
    codes = (
        torch.arange(out_features * in_features, dtype=torch.int32)
        .reshape(out_features, in_features)
        % (maxq + 1)
    )
    # Power-of-two scales let the default affine packer recover the exact codes.
    scales = torch.full((out_features, groups), 0.125, dtype=torch.float16)
    zeros = (
        torch.arange(out_features * groups, dtype=torch.int32).reshape(out_features, groups)
        % (maxq + 1)
    )
    weight = _weight_from_codes(codes, scales, zeros, g_idx)
    linear = _linear(in_features, out_features, bias=False, weight=weight)

    explicit = _module(
        bits, in_features, out_features, group_size, fmt=fmt, bias=False
    )
    explicit.pack_with_codes(
        linear, scales=scales, zeros=zeros, g_idx=g_idx, codes=codes
    )

    default = _module(
        bits, in_features, out_features, group_size, fmt=fmt, bias=False
    )
    if in_features % 32 == 0 and out_features % 32 == 0:
        default.pack_block(linear, scales, zeros, g_idx)
    else:
        default.pack_original(linear, scales, zeros, g_idx)

    for name in ("qweight", "qzeros", "scales", "g_idx"):
        assert _bytes_equal(getattr(explicit, name), getattr(default, name))


def test_pack_with_codes_preserves_fp16_scale_bits_and_bias():
    bits, in_features, out_features, group_size = 4, 64, 32, 16
    maxq = (1 << bits) - 1
    codes = (
        torch.arange(out_features * in_features, dtype=torch.int32)
        % (maxq + 1)
    ).reshape(out_features, in_features)
    g_idx = torch.arange(in_features, dtype=torch.int32) // group_size
    # Include the smallest FP16 subnormal and the maximum finite FP16 scale.
    row = torch.tensor(
        [2.0 ** -24, 1.0, 0.5, torch.finfo(torch.float16).max],
        dtype=torch.float16,
    )
    scales = row.repeat(out_features, 1)
    zeros = (
        torch.arange(out_features * (in_features // group_size), dtype=torch.int32)
        .reshape(out_features, in_features // group_size)
        % (maxq + 1)
    )

    linear = _linear(in_features, out_features, bias=True)
    module = _module(
        bits, in_features, out_features, group_size, fmt=FORMAT.GPTQ_V2, bias=True
    )
    module.pack_with_codes(
        linear, scales=scales, zeros=zeros, g_idx=g_idx, codes=codes
    )

    assert _bytes_equal(module.scales, scales.T.contiguous())
    assert torch.equal(module.bias, linear.bias)


def test_pack_with_codes_rejects_bad_codes_and_affine_metadata():
    bits, in_features, out_features = 4, 64, 32
    codes, scales, zeros, g_idx = _logical_inputs(
        bits, in_features, out_features, 32
    )
    linear = _linear(in_features, out_features, bias=False)
    module = _module(
        bits, in_features, out_features, 32, fmt=FORMAT.GPTQ_V2, bias=False
    )
    maxq = (1 << bits) - 1

    def rejects(**kwargs):
        params = {"scales": scales, "zeros": zeros, "g_idx": g_idx, "codes": codes}
        params.update(kwargs)
        with pytest.raises((ValueError, TypeError)):
            module.pack_with_codes(linear, **params)
        assert "qweight" not in module._buffers

    rejects(codes=codes.to(torch.float32))
    rejects(codes=codes.to(torch.int16))
    rejects(codes=codes[:-1])
    bad = codes.clone()
    bad[0, 0] = -1
    rejects(codes=bad)
    bad = codes.clone()
    bad[0, 0] = maxq + 1
    rejects(codes=bad)

    rejects(scales=scales.to(torch.bfloat16))
    rejects(scales=scales[:, :-1])
    bad_scales = scales.clone()
    bad_scales[0, 0] = float("nan")
    rejects(scales=bad_scales)
    bad_scales = scales.clone()
    bad_scales[0, 0] = 0.0
    rejects(scales=bad_scales)
    bad_scales = scales.clone()
    bad_scales[0, 0] = -1.0
    rejects(scales=bad_scales)

    rejects(zeros=zeros[:, :-1])
    bad_zeros = zeros.float()
    bad_zeros[0, 0] = 0.5
    rejects(zeros=bad_zeros)
    bad_zeros = zeros.double()
    bad_zeros[0, 0] = 1.0 + 2**-30
    rejects(zeros=bad_zeros)
    bad_zeros = zeros.clone()
    bad_zeros[0, 0] = -1
    rejects(zeros=bad_zeros)
    bad_zeros = zeros.clone()
    bad_zeros[0, 0] = maxq + 1
    rejects(zeros=bad_zeros)
    rejects(zeros=zeros.bool())

    rejects(g_idx=g_idx[:-1])
    rejects(g_idx=g_idx.to(torch.float32))
    bad_g_idx = g_idx.to(torch.uint64)
    bad_g_idx[-1:] = torch.tensor([2**64 - 1], dtype=torch.uint64)
    rejects(g_idx=bad_g_idx)
    bad_g_idx = g_idx.clone()
    bad_g_idx[-1] = 2
    rejects(g_idx=bad_g_idx)


@pytest.mark.parametrize("value", [1e-9, 65536.0])
def test_pack_with_codes_rejects_fp16_scale_overflow_and_underflow(value):
    bits, in_features, out_features = 4, 64, 32
    codes, scales, zeros, g_idx = _logical_inputs(
        bits, in_features, out_features, 32
    )
    scales = scales.to(torch.float32)
    scales[0, 0] = value
    linear = _linear(in_features, out_features, bias=False)
    module = _module(
        bits, in_features, out_features, 32, fmt=FORMAT.GPTQ_V2, bias=False
    )
    with pytest.raises(ValueError, match="cannot be stored as fp16"):
        module.pack_with_codes(
            linear, scales=scales, zeros=zeros, g_idx=g_idx, codes=codes
        )


@pytest.mark.parametrize("bits", [2, 4, 8])
@pytest.mark.parametrize(
    ("in_features", "out_features"),
    [(64, 32), (63, 19)],
)
def test_pack_with_codes_state_dict_round_trip(bits, in_features, out_features):
    group_size = 32
    codes, scales, zeros, g_idx = _logical_inputs(
        bits, in_features, out_features, group_size
    )
    linear = _linear(in_features, out_features, bias=True).to(torch.float16)
    source = _module(
        bits, in_features, out_features, group_size,
        fmt=FORMAT.GPTQ_V2, bias=True,
    )
    source.pack_with_codes(
        linear, scales=scales, zeros=zeros, g_idx=g_idx, codes=codes
    )

    target = _module(
        bits, in_features, out_features, group_size,
        fmt=FORMAT.GPTQ_V2, bias=True, register_buffers=True,
    )
    target.load_state_dict(source.state_dict())
    for name in ("qweight", "qzeros", "scales", "g_idx", "bias"):
        assert _bytes_equal(getattr(source, name), getattr(target, name))

    source.post_init()
    target.post_init()
    torch.testing.assert_close(
        source.dequantize_weight(dtype=torch.float32),
        target.dequantize_weight(dtype=torch.float32),
        rtol=0,
        atol=0,
    )


def test_pack_module_dispatches_explicit_codes_and_marks_qzero_format():
    bits, in_features, out_features = 4, 64, 32
    codes, scales, zeros, g_idx = _logical_inputs(
        bits, in_features, out_features, 32
    )
    config = GPTQConfig(
        bits=bits,
        group_size=32,
        desc_act=False,
        sym=False,
        placement=PlacementConfig(device="cpu"),
        pack_impl="block",
        format=FORMAT.GPTQ_V2,
        offload=OffloadConfig(enabled=False),
    )
    linear = _linear(in_features, out_features, bias=True)
    module = _module(
        bits, in_features, out_features, 32, fmt=FORMAT.GPTQ_V2
    )
    label = pack_module(
        module=module,
        layer=linear,
        name="proj",
        scales=scales,
        zeros=zeros,
        g_idx=g_idx,
        quantization=config,
        device="cpu",
        codes=codes,
    )
    assert label == "module.pack_with_codes"
    assert module.qzero_format() == 2
    assert module._checkpoint_format_on_disk == FORMAT.GPTQ_V2
    _assert_matches_oracle(
        module, codes, scales, zeros, g_idx, linear_bias=linear.bias
    )


def test_pack_module_explicit_codes_fails_for_kernel_without_method():
    bits, in_features, out_features = 4, 64, 32
    codes, scales, zeros, g_idx = _logical_inputs(
        bits, in_features, out_features, 32
    )
    linear = _linear(in_features, out_features, bias=False)
    module = _module(bits, in_features, out_features, 32, fmt=FORMAT.GPTQ_V2, bias=False)
    module.pack_with_codes = None
    with pytest.raises(NotImplementedError, match="pack_with_codes"):
        pack_module(
            module=module,
            layer=linear,
            name="proj",
            scales=scales,
            zeros=zeros,
            g_idx=g_idx,
            codes=codes,
        )


def test_pack_module_default_path_without_codes_is_unchanged():
    bits, in_features, out_features = 4, 64, 32
    groups = 2
    codes = (
        torch.arange(out_features * in_features, dtype=torch.int32)
        .reshape(out_features, in_features)
        % (1 << bits)
    )
    scales = torch.full((out_features, groups), 0.125, dtype=torch.float16)
    zeros = torch.zeros((out_features, groups), dtype=torch.int32)
    g_idx = torch.arange(in_features, dtype=torch.int32) // 32
    weight = _weight_from_codes(codes, scales, zeros, g_idx)
    linear = _linear(in_features, out_features, bias=False, weight=weight)
    config = GPTQConfig(
        bits=bits,
        group_size=32,
        desc_act=False,
        sym=False,
        placement=PlacementConfig(device="cpu"),
        pack_impl="block",
        format=FORMAT.GPTQ_V2,
        offload=OffloadConfig(enabled=False),
    )
    explicit_module = _module(
        bits, in_features, out_features, 32, fmt=FORMAT.GPTQ_V2, bias=False
    )
    explicit_label = pack_module(
        module=explicit_module,
        layer=linear,
        name="proj",
        scales=scales,
        zeros=zeros,
        g_idx=g_idx,
        quantization=config,
        device="cpu",
        codes=codes,
    )
    assert explicit_label == "module.pack_with_codes"

    default_module = _module(
        bits, in_features, out_features, 32, fmt=FORMAT.GPTQ_V2, bias=False
    )
    default_label = pack_module(
        module=default_module,
        layer=linear,
        name="proj",
        scales=scales,
        zeros=zeros,
        g_idx=g_idx,
        quantization=config,
        device="cpu",
    )
    assert default_label == "module.pack_block"
    for name in ("qweight", "qzeros", "scales", "g_idx"):
        assert _bytes_equal(
            getattr(explicit_module, name),
            getattr(default_module, name),
        )
