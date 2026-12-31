# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Swordfish keeps the checkpoint bias wide through its epilogue (#9524).

``SwordfishLinear``/``AwqSwordfishLinear.post_init`` narrowed the registered
bias to the module compute dtype, so an FP32 checkpoint value such as
``-65536`` became ``-inf`` in FP16 before the first forward. The forward then
added that already-narrowed value to a kernel result that had itself been
rounded to FP16/BF16.

The native Swordfish ABI has no bias epilogue, so a biased layer reconstructs
the weight for the call and uses ``linear_wide_bias``: the reduction and the
bias add stay in FP32 and the result is rounded exactly once. This CPU-only
test exercises the module state transition and the epilogue math; it does not
claim native-kernel coverage.
"""

from __future__ import annotations

from unittest import mock

import pytest
import torch

import gptqmodel.nn_modules.qlinear.swordfish as sfmod
from gptqmodel.nn_modules.qlinear.swordfish import AwqSwordfishLinear, SwordfishLinear
from gptqmodel.utils.backend import BACKEND


IN_FEATURES = 64
OUT_FEATURES = 64


def _build_layer(cls, dtype: torch.dtype):
    kwargs = {
        "bits": 4,
        "group_size": -1,
        "desc_act": False,
        "sym": True,
        "in_features": IN_FEATURES,
        "out_features": OUT_FEATURES,
        "bias": True,
        "dtype": dtype,
        "backend": BACKEND.SWORDFISH,
        "pack_dtype": torch.int32,
    }
    if cls is AwqSwordfishLinear:
        kwargs["register_buffers"] = True
    with (
        mock.patch.object(cls, "cached_validate_once", return_value=(True, None)),
        mock.patch.object(cls, "_validate", return_value=(True, None)),
    ):
        return cls(**kwargs)


def _post_init(layer) -> None:
    patches = [
        mock.patch.object(
            sfmod,
            "swordfish_prepack_B",
            side_effect=lambda packed, *args, **kwargs: packed,
        ),
        mock.patch.object(
            sfmod,
            "swordfish_prepack_awq_B",
            side_effect=lambda packed, *args, **kwargs: packed,
            create=True,
        )
    ]
    if isinstance(layer, AwqSwordfishLinear):
        patches.append(
            mock.patch.object(
                sfmod,
                "_unpack_cols_torch",
                side_effect=lambda packed, bits, groups, out_features: torch.full(
                    (groups, out_features), 8, dtype=torch.int32
                ),
            )
        )
    for patch in patches:
        patch.start()
    try:
        layer.post_init()
    finally:
        for patch in reversed(patches):
            patch.stop()


CHECKPOINT_BIAS = torch.tensor(
    [-65536.0, 32769.5, 1.0009765625, 65520.0, -1e-45],
    dtype=torch.float32,
)


@pytest.mark.parametrize("cls", [SwordfishLinear, AwqSwordfishLinear], ids=["gptq", "awq"])
@pytest.mark.parametrize("compute_dtype", [torch.float16, torch.bfloat16])
def test_swordfish_post_init_preserves_checkpoint_bias(cls, compute_dtype):
    layer = _build_layer(cls, compute_dtype)
    bias = torch.zeros(OUT_FEATURES, dtype=torch.float32)
    bias[: CHECKPOINT_BIAS.numel()] = CHECKPOINT_BIAS
    layer.bias = bias
    registered = layer.bias

    _post_init(layer)

    # ``post_init`` must not replace or narrow the registered checkpoint buffer.
    assert layer.bias is registered
    assert layer.bias.dtype is torch.float32
    assert layer.bias.shape == (OUT_FEATURES,)
    torch.testing.assert_close(layer.bias, bias, rtol=0, atol=0)
    assert torch.isfinite(layer.bias).all()


@pytest.mark.parametrize("cls", [SwordfishLinear, AwqSwordfishLinear], ids=["gptq", "awq"])
@pytest.mark.parametrize("compute_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("weight_rows", "bias_value"),
    [
        # 65504 is representable in FP16, but -65503 rounds to -65504 in FP16.
        # Rounding the bias before the add therefore yields 0 instead of 1.
        (1, -65503.0),
        # The wide product is outside the FP16 range; only the wide bias
        # cancels it back to zero. A rounded product is inf.
        (2, -131008.0),
    ],
    ids=["bias-rounding", "product-overflow"],
)
def test_swordfish_forward_adds_wide_bias_before_rounding(
    cls, compute_dtype, weight_rows, bias_value
):
    layer = _build_layer(cls, compute_dtype)
    bias = torch.full((OUT_FEATURES,), bias_value, dtype=torch.float32)
    layer.bias = bias
    _post_init(layer)
    stored_bias = layer.bias.clone()

    # Unit activation, a weight whose first ``weight_rows`` rows are 65504.
    # The independent FP64 oracle below adds the original FP32 bias to the
    # complete reduction and rounds once.
    weight = torch.zeros((IN_FEATURES, OUT_FEATURES), dtype=compute_dtype)
    weight[:weight_rows] = 65504.0
    x = torch.zeros((1, IN_FEATURES), dtype=compute_dtype)
    x[0, :weight_rows] = 1.0

    def fake_dequant(*args, **kwargs):
        return weight

    def fake_native_mm(*args, **kwargs):
        # Mimic the native kernel: accumulate wide, then round to the
        # activation dtype before any bias is added.
        return (x @ weight).to(compute_dtype)

    with (
        mock.patch.object(
            sfmod, "swordfish_dequant_dense", side_effect=fake_dequant, create=True
        ),
        mock.patch.object(sfmod, "swordfish_mm", side_effect=fake_native_mm),
    ):
        with torch.inference_mode():
            actual = layer(x)

    oracle = (x.double() @ weight.double() + bias.double()).to(compute_dtype)
    assert actual.dtype is compute_dtype
    torch.testing.assert_close(actual, oracle, rtol=0, atol=0)
    # The registered bias is unchanged by the forward.
    assert layer.bias.dtype is torch.float32
    torch.testing.assert_close(layer.bias, stored_bias, rtol=0, atol=0)
