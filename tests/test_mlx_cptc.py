# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CPTC packed inference on MLX Metal."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch


mx = pytest.importorskip("mlx.core")

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.cptc import CPTCLinear
from gptqmodel.nn_modules.qlinear.mlx_cptc import MlxCPTCLinear
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.quantization.cptc import CPTCSpec
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


def _linear(in_features, out_features, *, bits=4, block_size=128, bias=True, seed=3):
    torch.manual_seed(seed)
    linear = CPTCLinear(
        bits, in_features, out_features, bias=bias, backend=BACKEND.CPTC,
        trellis_depth=16, table_q=6, block_size=block_size,
    )
    spec = CPTCSpec(bits=bits, trellis_depth=16, table_q=6, block_size=block_size)
    linear.cptc_packed.copy_(
        torch.randint(0, 256, linear.cptc_packed.shape, dtype=torch.uint8)
    )
    table = torch.randint(0, 127, (64,), dtype=torch.uint8)
    table[-1] = 0
    linear.cptc_table.copy_(table)
    linear.cptc_coeffs.copy_(torch.tensor(spec.coefficients(), dtype=torch.int32))
    linear.cptc_scale_bits.view(torch.float32).copy_(
        torch.rand(linear.cptc_scale_bits.shape) * 0.5 + 0.1
    )
    if bias:
        linear.bias.copy_(torch.randn(out_features))
    return linear


def _mlx_linear(linear):
    return MlxCPTCLinear(
        linear.in_features,
        linear.out_features,
        linear.cptc_packed.numpy(),
        linear.cptc_table.numpy(),
        linear.cptc_coeffs.numpy(),
        linear.cptc_scale_bits.view(torch.float32).numpy(),
        bits=linear.bits,
        trellis_depth=linear.spec.trellis_depth,
        table_q=linear.spec.table_q,
        block_size=linear.spec.block_size,
        bias=linear.bias.numpy() if linear.bias is not None else None,
    )


@pytest.mark.parametrize("in_features,out_features,bits,block_size", [
    (128, 5, 4, 128),
    (256, 7, 3, 128),
    (300, 6, 4, 128),
    (256, 8, 2, 256),
])
def test_mlx_cptc_forward_matches_torch(
    in_features, out_features, bits, block_size,
):
    linear = _linear(
        in_features, out_features, bits=bits, block_size=block_size,
    )
    x = torch.randn(4, in_features)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=5e-5,
    )


def test_mlx_cptc_prefill_path_matches_torch():
    linear = _linear(512, 33, bits=4, block_size=128, bias=False)
    x = torch.randn(17, 512)
    expected = linear(x)
    actual = _mlx_linear(linear)(mx.array(x.numpy()))
    mx.eval(actual)
    np.testing.assert_allclose(
        np.array(actual), expected.detach().numpy(), rtol=0, atol=1e-1,
    )


def test_mlx_cptc_registry_and_auto_selection():
    selected = select_quant_linear(
        bits=4, group_size=-1, desc_act=False, sym=True,
        backend=BACKEND.MLX, format=FORMAT.CPTC, quant_method=METHOD.CPTC,
        device=DEVICE.MPS, pack_dtype=torch.int32, dtype=torch.float16,
    )
    assert selected.__name__ == "CPTCMlxQuantLinear"

    from gptqmodel.models.loader import _auto_select_mlx_backend

    class Config:
        def to_dict(self):
            return {"model_type": "qwen2"}

    qcfg = SimpleNamespace(
        bits=4, group_size=-1, desc_act=False, sym=True,
        pack_dtype=torch.int32, dynamic=None, rotation=None,
    )
    assert _auto_select_mlx_backend(
        BACKEND.AUTO, DEVICE.MPS, Config(), qcfg,
        METHOD.CPTC, FORMAT.CPTC, None,
    ) == BACKEND.MLX
