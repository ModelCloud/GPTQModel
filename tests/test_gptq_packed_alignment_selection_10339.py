# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AUTO shape dispatch must mirror GPTQ packed-dimension alignment.

3-bit and planar (5/6/7-bit) GPTQ packing consumes whole 32-code blocks, so
``GPTQQuantLinear._validate`` rejects either dimension when it is not
divisible by 32. The same layout goes to both AUTO and its Torch fallback,
so the dispatcher must reject these widths before returning either kernel.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.utils import importer
from gptqmodel.utils.backend import BACKEND


pytestmark = [pytest.mark.cpu]


def _auto_kernel_class():
    """A non-auto-padding AUTO kernel so the bridge returns a dispatcher."""

    declarations = {
        name: getattr(TorchLinear, name)
        for name in dir(TorchLinear)
        if name.startswith("SUPPORTS") and not callable(getattr(TorchLinear, name))
    }
    declarations["SUPPORTS_AUTO_PADDING"] = False
    declarations["SUPPORTS_BACKEND_SELECTION"] = False
    return type("_AutoKernel", (TorchLinear,), declarations)


_AutoKernel = _auto_kernel_class()


@pytest.fixture
def auto_kernel_registry(monkeypatch):
    monkeypatch.setattr(
        importer,
        "AUTO_BACKEND_KERNEL_MAPPING",
        {
            METHOD.GPTQ: {
                FORMAT.GPTQ: {
                    BACKEND.GPTQ_TRITON: _AutoKernel,
                    BACKEND.GPTQ_TORCH: TorchLinear,
                }
            }
        },
        raising=False,
    )
    importer.clear_validation_cache()
    yield
    importer.clear_validation_cache()


def _select_shape_blind(bits: int):
    return importer.hf_select_quant_linear(
        bits=bits,
        group_size=16,
        desc_act=False,
        sym=True,
        checkpoint_format="gptq",
        device_map={"": "cpu"},
        pack=False,
    )


@pytest.mark.parametrize("bits", [3, 5, 6, 7])
@pytest.mark.parametrize(
    ("in_features", "out_features"),
    [(48, 64), (64, 48), (48, 48), (49, 64), (None, 48)],
    ids=["in_tail", "out_tail", "both_tails", "partial_group", "unknown_input"],
)
def test_auto_dispatch_rejects_misaligned_packed_widths(
    auto_kernel_registry, bits, in_features, out_features
):
    selected = _select_shape_blind(bits)

    dim_name = "out_features" if in_features in (None, 64) else "in_features"
    with pytest.raises(NotImplementedError) as exc_info:
        selected.kernel_for_width(in_features, out_features)
    assert f"`{dim_name}` divisible by 32" in str(exc_info.value)
    if in_features is not None:
        with pytest.raises(NotImplementedError) as construct_exc:
            selected(bits, 16, False, True, in_features, out_features, False)
        assert f"`{dim_name}` divisible by 32" in str(construct_exc.value)


@pytest.mark.parametrize("bits", [3, 5, 6, 7])
def test_auto_dispatch_keeps_auto_kernel_for_32_aligned_packed_widths(
    auto_kernel_registry, bits
):
    selected = _select_shape_blind(bits)

    module = selected(bits, 16, False, True, 64, 64, False)
    assert type(module) is _AutoKernel


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_auto_dispatch_keeps_non_packed_widths_unconstrained(
    auto_kernel_registry, bits
):
    selected = _select_shape_blind(bits)

    module = selected(bits, 16, False, True, 48, 48, False)
    assert type(module) is _AutoKernel

    padded_module = selected(bits, 16, False, True, 49, 48, False)
    assert type(padded_module) is TorchLinear


@pytest.mark.parametrize(
    ("kernel", "bits"),
    [(TorchLinear, 3), (TorchLinear, 5), (TorchLinear, 6), (TorchLinear, 7), (SinqLinear, 3)],
)
def test_packed_alignment_matches_runtime_validation(kernel, bits):
    ok, err = kernel._validate(
        bits=bits,
        group_size=16,
        desc_act=False,
        sym=kernel is TorchLinear,
        in_features=48,
        out_features=64,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )

    assert ok is False
    assert isinstance(err, NotImplementedError)
    assert "divisible by 32" in str(err)
