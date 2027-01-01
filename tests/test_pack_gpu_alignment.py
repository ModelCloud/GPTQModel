# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0


import dataclasses

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model import pack_module


@torch.inference_mode()
def test_pack_gpu_raises_on_misaligned_qzeros():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for GPU pack alignment test")

    target_index = 0
    torch.cuda.set_device(target_index)

    in_features = 128
    out_features = 16
    layer_name = "model.layers.0.linear_attn.in_proj_qkvz"

    linear = torch.nn.Linear(in_features, out_features, bias=False)

    quant_module = TorchLinear(
        bits=4,
        group_size=in_features,
        sym=True,
        desc_act=True,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        pack_dtype=torch.int32,
        backend=BACKEND.TORCH,
        name=layer_name,
        lm_head_name="lm_head",
        register_buffers=True,
    )

    # Craft qzeros with a single column to reproduce the misalignment reported during pack_gpu.
    q_zeros = torch.zeros((1, out_features), dtype=torch.int32)
    q_scales = torch.ones((1, out_features), dtype=torch.float32)
    q_g_idx = torch.zeros(in_features, dtype=torch.int32)

    quant_config = QuantizeConfig(
        bits=4,
        group_size=in_features,
        desc_act=True,
        sym=True,
        pack_impl="gpu",
        pack_dtype=torch.int32,
        placement=PlacementConfig(device=f"cuda:{target_index}"),
        offload=OffloadConfig(enabled=False),
    )

    pack_module(
        module=quant_module,
        layer=linear,
        name=layer_name,
        scales=q_scales,
        zeros=q_zeros,
        g_idx=q_g_idx,
        quantization=quant_config,
    )

    assert quant_module.qweight.shape == torch.Size([16, 16])
    assert quant_module.qzeros.shape == torch.Size([16, 1])
    assert quant_module.scales.shape == torch.Size([16, 1])


def test_resolve_pack_device_keeps_the_assigned_device_ordinal():
    """A concrete assignment must win over the loader's index-less DEVICE enum."""

    from gptqmodel.models._const import DEVICE
    from gptqmodel.utils.model import resolve_pack_device

    quant_config = QuantizeConfig(bits=4, placement=PlacementConfig(device="cuda:0"), offload=OffloadConfig(enabled=False))
    # The loader normalizes `device` to the index-less enum.
    quant_config.placement = dataclasses.replace(quant_config.placement, device=DEVICE.CUDA)

    assert resolve_pack_device(quant_config) == torch.device("cuda:0")
    assert resolve_pack_device(quant_config, torch.device("cuda:1")) == torch.device("cuda:1")
    # A CPU assignment must not disable the historical GPU pre-select.
    assert resolve_pack_device(quant_config, torch.device("cpu")) == torch.device("cuda:0")
