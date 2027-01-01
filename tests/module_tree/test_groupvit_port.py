# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.groupvit import GroupViTQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.groupvit.checkpoint import checkpoint_key
from gptqmodel.models.ports.groupvit.configuration import GroupViTConfig, GroupViTTextConfig
from gptqmodel.models.ports.groupvit.modeling import Cross, GroupViTModel, GroupViTTextModel, GroupViTVisionModel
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
    cross.eval()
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


_PARITY_CONFIG = {
    "projection_dim": 8,
    "projection_intermediate_dim": 16,
    "text_config": {
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "max_position_embeddings": 8,
        "vocab_size": 32,
        "eos_token_id": 2,
    },
    "vision_config": {
        "hidden_size": 16,
        "intermediate_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "image_size": 8,
        "patch_size": 4,
        "depths": (1, 1, 1),
        "num_group_tokens": (4, 2, 0),
        "num_output_groups": (4, 2, 2),
        "assign_mlp_ratio": (0.5, 4),
    },
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_groupvit_reference_parity(dtype):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers import GroupViTConfig as ReferenceConfig
    from transformers import GroupViTModel as ReferenceModel

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(77)
        reference = ReferenceModel(ReferenceConfig(**_PARITY_CONFIG)).eval()
        model = GroupViTModel(GroupViTConfig(**_PARITY_CONFIG)).eval()
    mapped = {checkpoint_key(name): value for name, value in reference.state_dict().items()}
    model.load_state_dict(mapped, strict=True)
    reference, model = reference.to(dtype), model.to(dtype)
    pixel_values = torch.randn(2, 3, 8, 8, generator=torch.Generator().manual_seed(4), dtype=dtype)
    input_ids = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 2], [0, 7, 8, 9, 10, 2, 2, 2]])
    attention_mask = torch.tensor([[1] * 8, [1, 1, 1, 1, 1, 1, 0, 0]])
    with torch.inference_mode():
        expected = reference(
            pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask, output_segmentation=True
        )
        actual = model(
            pixel_values=pixel_values, input_ids=input_ids, attention_mask=attention_mask, output_segmentation=True
        )
    for name in ("logits_per_image", "image_embeds", "text_embeds", "segmentation_logits"):
        # Tiny FP32 reduction differences are amplified by both segmentation logit scales.
        atol = {"image_embeds": 1e-6, "text_embeds": 1e-6, "logits_per_image": 4e-6, "segmentation_logits": 4e-5}
        torch.testing.assert_close(actual[name], expected[name], atol=atol[name] if dtype == torch.float32 else 0, rtol=0)


def test_groupvit_defaults_to_eager_and_rejects_sdpa():
    model = GroupViTModel(GroupViTConfig(**_PARITY_CONFIG))
    assert model.config._attn_implementation == "eager"
    assert model.text_model.config._attn_implementation == "eager"
    with pytest.raises(ValueError, match="does not support"):
        GroupViTModel(GroupViTConfig(**_PARITY_CONFIG, attn_implementation="sdpa"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_group_assignment_training_matches_reference(dtype):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.groupvit.modeling_groupvit import GroupViTAssignAttention

    settings = SimpleNamespace(hidden_size=16, assign_eps=1.0, attention_dropout=0.0)
    local = Cross(settings, 1, pre_scale=False).to(dtype)
    reference = GroupViTAssignAttention(settings).to(dtype)
    with torch.no_grad():
        for local_name, ref_name in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("out", "proj")):
            getattr(reference, ref_name).weight.copy_(getattr(local, local_name).weight)
            getattr(reference, ref_name).bias.copy_(getattr(local, local_name).bias)
    groups = torch.randn(2, 4, 16, generator=torch.Generator().manual_seed(9), dtype=dtype)
    patches = torch.randn(2, 7, 16, generator=torch.Generator().manual_seed(10), dtype=dtype)
    torch.manual_seed(123)
    actual = local(groups, patches, hard=True)
    torch.manual_seed(123)
    expected, _ = reference(groups, patches)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("standalone", [False, True])
def test_groupvit_roundtrip(tmp_path, recipe, standalone):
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
    dense = GroupViTVisionModel(config.vision_config) if standalone else GroupViTModel(config)
    dense.eval().bfloat16()
    state = dense.state_dict()
    prefix = "vision_model.stages.0.layers.0."
    state["vision_model.encoder.stages.0.layers.0.self_attn.q_proj.weight"] = state.pop(prefix + "self_attn.q.weight")
    src = tmp_path / "nested/groupvit"
    dense.save(src, state_dict=state)
    if not standalone:
        write_clip_tokenizer(src)
    (src / "preprocessor_config.json").write_text(json.dumps({"size": 64, "crop_size": 64}))
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    model = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(offline=True, subfolder="nested/groupvit"), **options)
    images = torch.randint(0, 256, (4, 3, 64, 64), dtype=torch.uint8, generator=torch.Generator().manual_seed(234))
    rows = [dict(model.processor(image)) for image in images]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    model.save(dst)
    packed = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert {name for name, m in packed.model.named_modules() if isinstance(m, BaseQuantLinear)} == {
        prefix + target for target in TARGETS
    }
    with torch.inference_mode():
        if standalone:
            assert packed.tokenizer is None
            pixels = packed.processor(images[:2]).pixel_values.bfloat16()
            features = packed.model(pixel_values=pixels)
            assert features.last_hidden_state.shape == (2, 4, config.vision_config.hidden_size)
            torch.testing.assert_close(features.pooler_output, features.last_hidden_state.mean(1))
            torch.testing.assert_close(
                features.last_hidden_state, model.model(pixel_values=pixels).last_hidden_state, atol=0, rtol=0
            )
            return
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


def test_groupvit_vision_rejects_missing_pooling_stage():
    from gptqmodel.models.ports.groupvit.configuration import GroupViTVisionConfig

    with pytest.raises(ValueError, match="pooling stage"):
        GroupViTVisionConfig(depths=[6, 3])


def test_groupvit_vision_matches_joint_tower():
    config = GroupViTConfig(**_PARITY_CONFIG)
    joint = GroupViTModel(config).eval()
    standalone = GroupViTVisionModel(config.vision_config).eval()
    standalone.vision_model.load_state_dict(joint.vision_model.state_dict())
    pixels = torch.randn(2, 3, 8, 8, generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        output = standalone(pixel_values=pixels)
        torch.testing.assert_close(output.last_hidden_state, joint.vision_model(pixels, routes=[]), atol=0, rtol=0)
        torch.testing.assert_close(output.pooler_output, joint.vision_model(pixels), atol=0, rtol=0)


def test_groupvit_vision_mixer_activation():
    pytest.importorskip("transformers")
    from transformers import GroupViTVisionConfig as ReferenceConfig
    from transformers import GroupViTVisionModel as ReferenceModel

    from gptqmodel.models.ports.groupvit.configuration import GroupViTVisionConfig

    config = {**_PARITY_CONFIG["vision_config"], "hidden_act": "relu"}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(77)
        reference = ReferenceModel(ReferenceConfig(**config)).eval()
        model = GroupViTVisionModel(GroupViTVisionConfig(**config)).eval()
        pixels = torch.randn(2, 3, 8, 8)
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()})
    with torch.inference_mode():
        expected = reference(pixel_values=pixels)
        actual = model(pixel_values=pixels)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_groupvit_pretokenized_text_reload(tmp_path, recipe):
    config = GroupViTTextConfig(**_PARITY_CONFIG["text_config"])
    model = GroupViTTextModel(config).eval().bfloat16()
    source = tmp_path / "text"
    state = model.state_dict()
    query = "encoder.layers.0.self_attn.q"
    state[query + "_proj.weight"] = state.pop(query + ".weight")
    if recipe is GPTQConfig:
        state = {"text_model." + name: value for name, value in state.items()}
    model.save(source, state_dict=state)
    cpu = PlacementConfig(device="cpu")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "hub": HubConfig(offline=True),
                   "dtypes": DtypeConfig(compute=torch.bfloat16)}
    ids = torch.tensor([[0, 3, 5, 31, 31, 31], [0, 7, 9, 8, 4, 31]])
    mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1] * 6])
    inputs = {"input_ids": ids, "attention_mask": mask}
    dense = GPTQModel.load(source, placement=cpu, **options)
    torch.testing.assert_close(dense.model.state_dict(), model.state_dict(), rtol=0, atol=0)
    config = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    working = GPTQModel.load(source, quantization=config, **options)
    rows = [{k: v[i:i + 1] for k, v in inputs.items()} for i in range(2)]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    packed = GPTQModel.load(target, placement=cpu, **options)
    assert packed.tokenizer is None
    assert {name for name, m in packed.model.named_modules() if isinstance(m, BaseQuantLinear)} == {
        "encoder.layers.0." + name for name in TARGETS
    }
    with torch.inference_mode():
        result = packed.model(**inputs)
        torch.testing.assert_close(result.pooler_output, result.last_hidden_state[[0, 1], [3, 5]])
        torch.testing.assert_close(result.last_hidden_state, working.model(**inputs).last_hidden_state, rtol=0, atol=0)
