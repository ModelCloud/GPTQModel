# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.tt_blockfloat_quant import (
    _block_base_exponent,
    _quantize_embedding_on_grid,
    decompose_blockfloat,
)


@pytest.mark.parametrize("bits", [4, 8])
def test_tt_byte_code_install_avoids_int64_scratch_and_owns_its_storage(bits):
    layer = TTBlockfloatLinear(
        bits=bits,
        in_features=16,
        out_features=3,
        bias=False,
        backend=BACKEND.TT_BLOCKFLOAT,
        dtype=torch.float32,
    )
    codes = torch.arange(48, dtype=torch.uint8).remainder(1 << min(bits, 7)).reshape(16, 3).T
    exponents = torch.tensor([[-1], [0], [1]], dtype=torch.int8)
    canonical = codes.flatten().tolist()
    expected = canonical if bits == 8 else [
        lo + 16 * hi for lo, hi in zip(canonical[::2], canonical[1::2])
    ]
    expected = torch.tensor(expected, dtype=torch.uint8)
    levels = 1 << (bits - 2)
    weight = (codes.to(torch.float64) - (2 * levels - 1)) * (2.0 ** exponents.double()) / levels

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        layer.set_quantized_state(codes, exponents)

    codes.zero_()
    assert torch.equal(layer.codes, expected)
    assert torch.equal(layer.exponents, exponents)
    x = torch.eye(16, dtype=torch.float32)
    assert torch.equal(layer(x), weight.T.float())
    assert not any(
        e.name == "aten::_to_copy" and e.cpu_memory_usage == 8 * codes.numel()
        for e in profile.events()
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
