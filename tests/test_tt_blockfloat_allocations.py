# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.tt_xla import _dequantize_layout
from gptqmodel.utils.tt_blockfloat_quant import (
    _block_base_exponent,
    _quantize_embedding_on_grid,
    decompose_blockfloat,
)
from gptqmodel.utils.tt_packing import (
    dequantize_tt_packed_4bit,
    repack_gptq_for_tt,
    unpack_tt_byte_planes_4bit,
    unpack_tt_byte_planes_bf16,
)


def test_tt_exponent_recovery_reduces_magnitudes_without_a_weight_sized_copy():
    signed_codes = torch.tensor([-7, -6, -3, 0, 1, 4, 5, 6] * 2)
    exponents = torch.tensor([[-9, 3], [7, -2]], dtype=torch.int8)
    scales = 2.0 ** exponents.double().unsqueeze(-1)
    weight = (scales * signed_codes / 4).reshape(2, 32).float()

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        base = _block_base_exponent(weight.reshape(2, 2, 16))

    assert torch.equal(base.squeeze(-1), exponents.float())
    codes, actual_exponents = decompose_blockfloat(weight, bits=4)
    assert torch.equal(codes, (signed_codes + 7).repeat(4).reshape(2, 32).byte())
    assert torch.equal(actual_exponents, exponents)
    assert not any(
        e.name == "aten::abs" and e.cpu_memory_usage == weight.numel() * weight.element_size()
        for e in profile.events()
    )


def test_tt_embedding_reports_error_before_overwriting_its_tied_weight():
    class Model(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.embed = torch.nn.Embedding.from_pretrained(weight)
            self.head = torch.nn.Linear(16, weight.shape[0], bias=False, dtype=weight.dtype)
            self.head.weight = self.embed.weight

        def get_input_embeddings(self):
            return self.embed

    expected = torch.tensor([-1.5, -1.0, -0.75, 0.25, 0.5, 1.0, 1.25, 1.5] * 2)
    expected = expected.repeat(32, 1).to(torch.bfloat16)
    source = expected + 1 / 32
    model = Model(source.clone())
    reference_error = (source.double() - expected.double()).abs().sum() / source.double().abs().sum()

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        report = _quantize_embedding_on_grid(model, 4)

    assert model.embed.weight is model.head.weight
    assert torch.equal(model.embed(torch.arange(32)), expected)
    assert report["embed"]["norm_l1"] == pytest.approx(reference_error.item(), rel=1e-6)
    assert report["embed"]["on_grid"]
    assert not any(
        e.name == "aten::clone" and e.cpu_memory_usage == source.numel() * source.element_size()
        for e in profile.events()
    )


def _tt_layout(
    *, in_features: int = 256, out_features: int = 128, qzero_format: int = 2
):
    groups = max(1, in_features // 128)
    generator = torch.Generator().manual_seed(31)
    qweight = torch.randint(
        -(1 << 31), 1 << 31, (in_features // 8, out_features),
        dtype=torch.int32, generator=generator,
    )
    qzeros = torch.randint(
        -(1 << 31), 1 << 31, (groups, out_features // 8),
        dtype=torch.int32, generator=generator,
    )
    scales = torch.rand((groups, out_features), generator=generator, dtype=torch.float32).to(torch.bfloat16)
    g_idx = (torch.arange(in_features, dtype=torch.int32) // (in_features // groups)).contiguous()
    return repack_gptq_for_tt(
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
        g_idx=g_idx,
        bias=None,
        in_features=in_features,
        out_features=out_features,
        group_size=in_features // groups,
        bits=4,
        pack_dtype=torch.int32,
        sym=True,
        planar=False,
        qzero_format=qzero_format,
    )


def test_repack_gptq_for_tt_stages_packed_words_without_extra_full_copy():
    in_features, out_features = 512, 128
    packed_bytes = in_features * out_features // 2
    generator = torch.Generator().manual_seed(37)
    qweight = torch.randint(
        -(1 << 31), 1 << 31, (in_features // 8, out_features),
        dtype=torch.int32, generator=generator,
    )
    qzeros = torch.zeros((4, out_features // 8), dtype=torch.int32)
    scales = torch.ones((4, out_features), dtype=torch.bfloat16)
    g_idx = (torch.arange(in_features, dtype=torch.int32) // 128).contiguous()

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        layout = repack_gptq_for_tt(
            qweight=qweight,
            qzeros=qzeros,
            scales=scales,
            g_idx=g_idx,
            bias=None,
            in_features=in_features,
            out_features=out_features,
            group_size=128,
            bits=4,
            pack_dtype=torch.int32,
            sym=True,
            planar=False,
            qzero_format=2,
        )

    assert not any(
        e.name == "aten::_to_copy" and (e.cpu_memory_usage or 0) >= packed_bytes
        for e in profile.events()
    )
    assert layout.zero_neg_one_active is False
    weight_bytes = layout.weight_bytes.clone()
    zero_bytes = layout.zero_bytes.clone()
    qweight.fill_(0)
    qzeros.fill_(0)
    assert torch.equal(layout.weight_bytes, weight_bytes)
    assert torch.equal(layout.zero_bytes, zero_bytes)


@pytest.mark.parametrize("qzero_format", [1, 2])
def test_dequantize_tt_packed_4bit_composes_in_place(qzero_format):
    layout = _tt_layout(qzero_format=qzero_format)
    in_features, out_features = layout.in_features, layout.out_features
    full_bytes = in_features * out_features * 4

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        actual = dequantize_tt_packed_4bit(layout)

    codes = unpack_tt_byte_planes_4bit(layout.weight_bytes)[:, :in_features].to(torch.float32)
    zeros = unpack_tt_byte_planes_4bit(layout.zero_bytes)[:, :out_features].to(torch.float32)
    g = layout.g_idx.to(torch.long)
    expected = (
        layout.scales.to(torch.float32)[g] * (codes.transpose(0, 1) - zeros[g])
    ).contiguous()
    assert torch.equal(actual, expected)
    assert not any(
        e.name in ("aten::sub", "aten::mul") and (e.cpu_memory_usage or 0) >= full_bytes
        for e in profile.events()
    )
    assert not any(e.name in ("aten::where", "aten::full_like") for e in profile.events())


def test_xla_layout_dequant_composes_in_place_and_skips_inactive_mask():
    layout = _tt_layout(qzero_format=2)
    in_features, out_features = layout.in_features, layout.out_features
    full_bytes = in_features * out_features * 2

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        actual = _dequantize_layout(layout)

    codes = unpack_tt_byte_planes_bf16(layout.weight_bytes)[:, :in_features]
    zeros = unpack_tt_byte_planes_bf16(layout.zero_bytes)[:, :out_features]
    g = layout.g_idx.to(torch.int64)
    expected = (layout.scales[g] * (codes.transpose(0, 1) - zeros[g])).contiguous()
    assert torch.equal(actual, expected)
    assert actual.dtype is torch.bfloat16 and actual.is_contiguous()
    assert not any(
        e.name in ("aten::sub", "aten::mul") and (e.cpu_memory_usage or 0) >= full_bytes
        for e in profile.events()
    )
    assert not any(e.name in ("aten::where", "aten::full_like") for e in profile.events())
