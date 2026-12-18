# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A ``sym=True`` checkpoint must decode the same on every GPTQ backend.

``sym=True`` fixes the zero point at ``2 ** (bits - 1)``.  Marlin's symmetric
scalar types apply that midpoint implicitly, while the portable Torch/Triton
kernels decode the checkpoint's ``qzeros`` words.  When a checkpoint stores a
per-group table instead of one uniform midpoint word, the two families used to
disagree silently: the portable kernels shifted every weight by
``(midpoint - stored) * scale``.  The loader now normalizes the whole table to
the midpoint for ``sym=True`` modules, and leaves ``sym=False`` tables alone.
"""

import pytest
import torch

from gptqmodel.nn_modules.qlinear import qzeros_word_for_dtype
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.utils.marlin import (
    marlin_import_exception,
    marlin_runtime_available,
    marlin_runtime_error,
)
from gptqmodel.utils.model import (
    _normalize_sym_qzeros_to_midpoint,
    gptqmodel_post_init,
)
from tests.accelerator_gates import requires_nvidia_cuda


BITS = 4
GROUP = 128
IN_FEATURES = 256
OUT_FEATURES = 256
PACK_FACTOR = 32 // BITS
MIDPOINT = 1 << (BITS - 1)


def _marlin_hardware_supported() -> bool:
    return requires_nvidia_cuda() and torch.cuda.get_device_capability()[0] >= 8


def _require_marlin_runtime() -> None:
    if marlin_import_exception is not None:
        pytest.skip(f"Marlin kernel unavailable: {marlin_import_exception}")
    if not marlin_runtime_available(torch.float16):
        pytest.skip(marlin_runtime_error(torch.float16))


def _pack_case(*, zeros_per_group, sym):
    """Pack one deterministic GPTQ layer whose zero points vary by group."""

    generator = torch.Generator().manual_seed(7)
    groups = len(zeros_per_group)
    codes = torch.randint(
        0, 1 << BITS, (IN_FEATURES, OUT_FEATURES), generator=generator, dtype=torch.int32
    )
    scales = (torch.rand(groups, OUT_FEATURES, generator=generator) * 0.05 + 0.02).to(torch.float16)
    zeros = (
        torch.tensor(zeros_per_group, dtype=torch.int32)
        .reshape(groups, 1)
        .expand(groups, OUT_FEATURES)
        .contiguous()
    )
    g_idx = (torch.arange(IN_FEATURES, dtype=torch.int32) // GROUP).clamp(max=groups - 1)

    rows = IN_FEATURES // PACK_FACTOR
    shifts = (torch.arange(PACK_FACTOR, dtype=torch.int32) * BITS).view(1, PACK_FACTOR, 1)
    qweight = ((codes.reshape(rows, PACK_FACTOR, OUT_FEATURES) << shifts).sum(1)).to(torch.int32)
    zero_shifts = (torch.arange(PACK_FACTOR, dtype=torch.int32) * BITS).view(1, 1, PACK_FACTOR)
    qzeros = (
        (zeros.reshape(groups, OUT_FEATURES // PACK_FACTOR, PACK_FACTOR) << zero_shifts)
        .sum(2)
        .to(torch.int32)
    )
    return {
        "codes": codes,
        "qweight": qweight,
        "qzeros": qzeros,
        "scales": scales,
        "g_idx": g_idx,
        "sym": sym,
    }


def _build(cls, case):
    module = cls(
        bits=BITS,
        group_size=GROUP,
        desc_act=False,
        sym=case["sym"],
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
        register_buffers=True,
    )
    with torch.no_grad():
        module.qweight.data.copy_(case["qweight"])
        module.qzeros.data.copy_(case["qzeros"])
        module.scales.data.copy_(case["scales"])
        module.g_idx.data.copy_(case["g_idx"])
    module.qzero_format(2)
    module.bias = None
    return module


def test_symmetric_table_is_normalized_whatever_its_values():
    """A non-uniform ``sym=True`` table is rewritten to one midpoint word."""

    case = _pack_case(zeros_per_group=[MIDPOINT, MIDPOINT - 1], sym=True)
    module = _build(TorchLinear, case)
    assert torch.unique(module.qzeros).numel() > 1

    container = torch.nn.ModuleList([module])
    _normalize_sym_qzeros_to_midpoint(container)

    expected = 0
    for lane in range(PACK_FACTOR):
        expected |= MIDPOINT << (BITS * lane)
    assert torch.equal(
        module.qzeros,
        torch.full_like(
            module.qzeros,
            qzeros_word_for_dtype(expected, module.qzeros.dtype),
        ),
    )


def test_asymmetric_table_is_left_alone():
    """The normalization owns ``sym=True`` only; ``sym=False`` keeps its data."""

    case = _pack_case(zeros_per_group=[3, 11], sym=False)
    module = _build(TorchLinear, case)
    before = module.qzeros.detach().clone()

    _normalize_sym_qzeros_to_midpoint(torch.nn.ModuleList([module]))

    assert torch.equal(module.qzeros, before)


@pytest.mark.skipif(
    not _marlin_hardware_supported(),
    reason="Marlin requires NVIDIA CUDA compute capability >= 8.0",
)
def test_torch_and_marlin_agree_on_a_nonuniform_symmetric_table():
    """The same packed checkpoint must decode identically on both backends."""

    _require_marlin_runtime()
    case = _pack_case(zeros_per_group=[MIDPOINT, MIDPOINT - 1], sym=True)
    torch_module = _build(TorchLinear, case).cuda()
    marlin_module = _build(MarlinLinear, case).cuda()
    model = torch.nn.ModuleList([torch_module, marlin_module])

    gptqmodel_post_init(model, use_act_order=False)

    x = torch.randn(4, IN_FEATURES, device="cuda", dtype=torch.float16)
    expected = torch_module(x)
    actual = marlin_module(x)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize(
    ("cuda_available", "hip", "capability", "expected"),
    [
        (False, None, (8, 0), False),
        (True, "6.0.0", (12, 0), False),
        (True, None, (7, 5), False),
        (True, None, (8, 0), True),
    ],
)
def test_marlin_hardware_gate(monkeypatch, cuda_available, hip, capability, expected):
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args, **kwargs: capability)

    assert _marlin_hardware_supported() is expected
