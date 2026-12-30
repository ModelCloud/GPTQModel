# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.groupvit import GroupViTQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.groupvit.configuration import GroupViTConfig
from gptqmodel.models.ports.groupvit.modeling import Cross, GroupViTModel
from gptqmodel.nn_modules.qlinear import BaseQuantLinear

from .owl_fixtures import TARGETS, TINY, write_clip_tokenizer


def test_released_plan():
    config = GroupViTConfig.load(Path(__file__).parents[1] / "fixtures/ports/groupvit")
    with torch.device("meta"):
        model = GroupViTModel(config)
    assert len(model.state_dict()) == 502
    plan = ModulePlan.from_tree(GroupViTQModel.module_tree)
    assert [len(stage.layers) for stage in model.vision_model.stages] == [6, 3, 3]
    for block in model.vision_model.stages[0].layers:
        owners = {key.rpartition(".")[0] for key in block.state_dict()}
        assert {k for k in owners if plan.find(k).quantize} == TARGETS
        assert owners - TARGETS == {"input_layernorm", "post_attn_layernorm"}
        assert GroupViTQModel.awq_fold_declarations(None, block) == []


def test_group_assignment():
    cross = Cross(
        GroupViTConfig(
            vision_config={"hidden_size": 2, "num_attention_heads": 1, "intermediate_size": 8}
        ).vision_config,
        1,
    )
    for layer in (cross.q, cross.k, cross.v, cross.out):
        torch.nn.init.eye_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    groups = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]])
    patches = torch.tensor([[[3.0, 0.0], [1.0, 0.0], [0.0, 2.0]]])
    routes = []
    torch.testing.assert_close(
        cross(groups, patches, hard=True, routes=routes), torch.tensor([[[4 / 3, 0.0], [0.0, 1.0], [0.0, 0.0]]])
    )
    torch.testing.assert_close(routes[0], ((groups @ patches.transpose(1, 2)) / 2**0.5).softmax(1))


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_groupvit_roundtrip(tmp_path, recipe):
    config = GroupViTConfig(
        **{
            **TINY,
            "vision_config": {
                **TINY["vision_config"],
                "num_hidden_layers": 3,
                "assign_mlp_ratio": [0.5, 2],
                "depths": [1, 1, 1],
                "num_group_tokens": [8, 4, 0],
                "num_output_groups": [8, 4, 4],
            },
        },
        projection_intermediate_dim=64,
    )
    dense = GroupViTModel(config).eval().bfloat16()
    state = dense.state_dict()
    prefix = "vision_model.stages.0.layers.0."
    state["vision_model.encoder.stages.0.layers.0.self_attn.q_proj.weight"] = state.pop(prefix + "self_attn.q.weight")
    src = tmp_path / "nested/groupvit"
    dense.save(src, state_dict=state)
    write_clip_tokenizer(src)
    (src / "preprocessor_config.json").write_text(json.dumps({"size": 64, "crop_size": 64}))
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, device="cpu", fallback=None)
    model = GPTQModel.load(tmp_path, quant=quant, hub=HubConfig(offline=True, subfolder="nested/groupvit"), **options)
    images = torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(234))
    rows = [dict(model.processor(image)) for image in images]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    model.save(dst)
    packed = GPTQModel.load(dst, device="cpu", hub=HubConfig(offline=True), **options)
    assert {name for name, m in packed.model.named_modules() if isinstance(m, BaseQuantLinear)} == {
        prefix + target for target in TARGETS
    }
    with torch.inference_mode():
        x = packed.processor(images[:2], text=["a", "b", "a b"])
        x["pixel_values"] = x["pixel_values"].bfloat16()
        y = packed.model(**x)
        assert y.logits_per_image.shape == (2, 3)
        assert y.logits_per_image.isfinite().all()
        torch.testing.assert_close(y.logits_per_image, model.model(**x).logits_per_image, atol=0, rtol=0)
        assert y.segmentation_logits is None
        masks = packed.model(**x, output_segmentation=True)
        torch.testing.assert_close(masks.logits_per_image, y.logits_per_image, atol=0, rtol=0)
        assert masks.segmentation_logits.shape == (2, 3, 64, 64)
        assert masks.segmentation_logits.isfinite().all()
        torch.testing.assert_close(
            masks.segmentation_logits, model.model(**x, output_segmentation=True).segmentation_logits,
            atol=0, rtol=0,
        )
        with pytest.raises(ValueError, match="text prompts"):
            packed.model(x["pixel_values"], output_segmentation=True)
