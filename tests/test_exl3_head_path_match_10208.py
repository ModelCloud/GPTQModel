# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""EXL3 head detection matches the full module path, not a leaf name (#10208)."""

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.looper.exllamav3_processor import EXL3Processor, clone_exllamav3_config_for_module
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.quantization.config import EXL3Config
from gptqmodel.utils.load_policy import PlacementConfig


def _processor(lm_head_name: str) -> EXL3Processor:
    processor = object.__new__(EXL3Processor)
    processor.lm_head_name = lm_head_name
    return processor


def _named_module(full_name: str) -> NamedModule:
    return NamedModule(
        torch.nn.Linear(4, 4, bias=False),
        name=full_name.rsplit(".", 1)[-1],
        full_name=full_name,
        layer_index=0,
    )


@pytest.mark.parametrize("lm_head_name", ["proj", "head", "output", "decoder"])
def test_short_custom_head_does_not_capture_same_leaf_projection(lm_head_name):
    cfg = EXL3Config(
        bits=4,
        head_bits=6,
        lm_head=True,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    processor = _processor(lm_head_name)
    head = _named_module(lm_head_name)
    projection = _named_module(f"model.layers.0.self_attn.{lm_head_name}")

    head_cfg = clone_exllamav3_config_for_module(cfg, head.full_name, lm_head_name=lm_head_name)
    projection_cfg = clone_exllamav3_config_for_module(
        cfg, projection.full_name, lm_head_name=lm_head_name
    )

    assert processor._is_lm_head(head) is True
    assert processor._is_lm_head(projection) is False
    assert head_cfg.head_bits == 6
    assert projection_cfg.head_bits is None
    assert processor._target_bits(head, head_cfg) == 6
    # A resolved config that still carries head_bits must not leak the head rate
    # to a same-leaf projection through the processor's selector.
    assert processor._target_bits(projection, head_cfg) == 4

    device = torch.device("cpu")
    assert processor._build_quant_args(head, head_cfg, device)["K"] == 6
    assert processor._build_quant_args(projection, projection_cfg, device)["K"] == 4


@pytest.mark.parametrize(
    "lm_head_name",
    ["transformer.output_layer", "lm_head.decoder", "pred_layer.proj"],
)
def test_nested_head_matches_only_its_full_path(lm_head_name):
    cfg = EXL3Config(
        bits=4,
        head_bits=6,
        lm_head=True,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    processor = _processor(lm_head_name)
    head = _named_module(lm_head_name)
    projection = _named_module(
        f"model.layers.0.self_attn.{lm_head_name.rsplit('.', 1)[-1]}"
    )

    head_cfg = clone_exllamav3_config_for_module(cfg, head.full_name, lm_head_name=lm_head_name)
    projection_cfg = clone_exllamav3_config_for_module(
        cfg, projection.full_name, lm_head_name=lm_head_name
    )

    assert processor._is_lm_head(head) is True
    assert processor._is_lm_head(projection) is False
    assert head_cfg.head_bits == 6
    assert projection_cfg.head_bits is None
    assert processor._target_bits(head, head_cfg) == 6
    assert processor._target_bits(projection, head_cfg) == 4
