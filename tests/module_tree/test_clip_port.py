# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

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
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.clip import CLIPImageClassificationQModel, CLIPQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.clip.configuration_clip import CLIPConfig
from gptqmodel.models.ports.native.clip.image_processing_pil_clip import CLIPImageProcessorPil
from gptqmodel.models.ports.native.clip.modeling_clip import CLIPForImageClassification, CLIPModel
from gptqmodel.nn_modules.qlinear import BaseQuantLinear

from .owl_fixtures import TARGETS, TINY, write_clip_tokenizer


def test_clip_released_plan():
    # openai/clip-vit-base-patch32 @ c237dc49a33fc61debc9276459120b7eac67e7ef
    config = CLIPConfig.load(Path(__file__).parents[1] / "fixtures/ports/clip")
    with torch.device("meta"):
        model = CLIPModel(config)
    plan = ModulePlan.from_tree(CLIPQModel.module_tree)
    assert len(model.vision_model.encoder.layers) == 12
    for layer in model.vision_model.encoder.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {owner for owner in owners if plan.find(owner).quantize} == TARGETS
        assert owners - TARGETS == {"input_layernorm", "post_attn_layernorm"}


def test_clip_classifier_inventory():
    # MF21377197/clip-vit-base-patch32-finetuned-eurosat @ 0640d50b4abdd42359f69a24e61816c5c329bacc
    config = CLIPConfig(num_labels=10)
    with torch.device("meta"):
        model = CLIPForImageClassification(config)
    shapes = {k: list(v.shape) for k, v in model.state_dict().items()}
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "497ccb02f73d82d07f187576671e275cf81cb12807c29c9b894aba52785af3af"
    assert CLIPImageClassificationQModel.module_tree == CLIPQModel.module_tree


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_class", [CLIPModel, CLIPForImageClassification])
def test_clip_image_calibration_and_reload(tmp_path, recipe, model_class):
    classifier = model_class is CLIPForImageClassification
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(924)
        native = model_class(CLIPConfig(**TINY, num_labels=3)).eval()
    state = native.state_dict()
    for key, alias in (("vision_model.encoder.layers.0.self_attn.q", "vision_model.encoder.layers.0.self_attn.q_proj"),
                       ("text_model.final_layernorm", "text_model.final_layer_norm")):
        if classifier and key.startswith("text_model."):
            continue
        state[alias + ".weight"] = state.pop(key + ".weight")
    native.save(tmp_path, state_dict=state)
    CLIPImageProcessorPil(size=64, crop_size=64).save(tmp_path)
    if not classifier:
        write_clip_tokenizer(tmp_path)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(),
                   "backend": BACKEND.TORCH, "hub": HubConfig(offline=True)}
    quant = recipe(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    images = torch.randint(0, 256, (3, 3, 72, 80), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    rows = [dict(loaded.processor(image, return_tensors="pt")) for image in images]
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"vision_model.encoder.layers.{i}.{path}" for i in range(2) for path in TARGETS
    }
    if classifier:
        assert packed.tokenizer is None
        with torch.inference_mode():
            pixels = packed.processor(images, return_tensors="pt").pixel_values.bfloat16()
            logits = packed.model(pixels).logits
            assert logits.shape == (3, 3)
            torch.testing.assert_close(logits, loaded.model(pixels).logits, atol=0, rtol=0)
            patches = packed.model.vision_model(pixels).last_hidden_state[:, 1:]
            expected = native.classifier.bfloat16()(patches.mean(1))
            torch.testing.assert_close(logits, expected, atol=0, rtol=0)
        return
    tokens = packed.tokenizer(["a", "a b"], padding=True, return_tensors="pt")
    assert tokens["input_ids"].tolist() == [[62, 1, 63, 63], [62, 1, 2, 63]]
    with torch.inference_mode():
        pixels = packed.processor(images, return_tensors="pt").pixel_values.bfloat16()
        args = {"pixel_values": pixels, "input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"]}
        result = packed.model(**args)
        assert result.logits_per_image.shape == (3, 2)
        assert result.logits_per_image.isfinite().all()
        torch.testing.assert_close(result.logits_per_image, loaded.model(**args).logits_per_image, atol=0, rtol=0)
        torch.testing.assert_close(result.logits_per_image, result.logits_per_text.T)
        torch.testing.assert_close(packed.model.text_model.final_layernorm.weight,
                                   native.text_model.final_layernorm.weight.bfloat16())


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("projected", [False, True])
def test_clip_vision_encoder(tmp_path, recipe, projected):
    from gptqmodel.models.ports.native.clip.configuration_clip import CLIPVisionConfig
    from gptqmodel.models.ports.native.clip.modeling_clip import CLIPVisionModel, CLIPVisionModelWithProjection

    model_class = CLIPVisionModelWithProjection if projected else CLIPVisionModel
    native = model_class(CLIPVisionConfig(**TINY["vision_config"], projection_dim=32)).eval()
    native.save(tmp_path)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(),
               "backend": BACKEND.TORCH, "hub": HubConfig(offline=True)}
    quant = recipe(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=False))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    images = torch.randint(0, 256, (2, 3, 72, 80), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    rows = [dict(loaded.processor(image, return_tensors="pt")) for image in images]
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        ("vision_model." if projected else "") + f"encoder.layers.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        pixels = packed.processor(images, return_tensors="pt").pixel_values.bfloat16()
        result = packed.model(pixels)
        expected = loaded.model(pixels)
        torch.testing.assert_close(result.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
        if not projected:
            assert "image_embeds" not in result
            torch.testing.assert_close(result.pooler_output, packed.model.final_layernorm(result.last_hidden_state[:, 0]))
            torch.testing.assert_close(result.pooler_output, expected.pooler_output, atol=0, rtol=0)
            return
        assert result.image_embeds.shape == (2, 32)
        torch.testing.assert_close(result.image_embeds, expected.image_embeds, atol=0, rtol=0)
        torch.testing.assert_close(packed.model.visual_projection.weight, native.visual_projection.weight.bfloat16())


def test_clip_vision_projected_plan():
    from gptqmodel.models.auto import select_model_definition
    from gptqmodel.models.ports.native.clip.configuration_clip import CLIPVisionConfig
    from gptqmodel.models.ports.native.clip.modeling_clip import CLIPVisionModelWithProjection

    config = CLIPVisionConfig.load(Path(__file__).parents[1] / "fixtures/ports/clip_vision_model")
    definition = select_model_definition(config.model_type, config)
    with torch.device("meta"):
        model = CLIPVisionModelWithProjection(config)
    assert model.visual_projection.weight.shape == (1024, 1280)
    assert len(model.vision_model.encoder.layers) == 32
    plan = ModulePlan.from_tree(definition.module_tree)
    owners = {name.rpartition(".")[0] for name in model.vision_model.encoder.layers[0].state_dict()}
    assert {owner for owner in owners if plan.find(owner).quantize} == TARGETS
    config.architectures = ["CLIPVisionModel"]
    assert select_model_definition(config.model_type, config).module_tree == definition.module_tree[1:]
    config.architectures = ["CLIPTextModel"]
    with pytest.raises(ValueError, match="CLIPVisionModelWithProjection"):
        select_model_definition(config.model_type, config)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("projected", [False, True])
def test_clip_text_encoder_pretokenized_reload(tmp_path, recipe, projected):
    from gptqmodel.models.ports.native.clip.configuration_clip import CLIPTextConfig
    from gptqmodel.models.ports.native.clip.modeling_clip import CLIPTextModel, CLIPTextModelWithProjection

    model_class = CLIPTextModelWithProjection if projected else CLIPTextModel
    native = model_class(CLIPTextConfig(**TINY["text_config"], projection_dim=16)).eval()
    prefix = "text_model." if projected else ""
    weights = native.state_dict()
    key = prefix + "encoder.layers.0.self_attn.q.weight"
    weights[key.replace(".q.", ".q_proj.")] = weights.pop(key)
    if not projected and recipe is GPTQConfig:
        weights = {"text_model." + name: value for name, value in weights.items()}
    native.save(tmp_path, state_dict=weights)
    cpu = PlacementConfig(device="cpu")
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(),
               "backend": BACKEND.TORCH, "hub": HubConfig(offline=True)}
    quant = recipe(bits=4, group_size=32, placement=cpu, fallback=None, offload=OffloadConfig(enabled=False))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    ids = torch.tensor([[62, 6, 5, 63], [62, 4, 63, 0]])
    rows = [{"input_ids": row, "attention_mask": row.ne(0).long()} for row in ids.split(1)]
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=cpu, **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"{prefix}encoder.layers.0.{path}" for path in TARGETS
    }
    with torch.inference_mode():
        mask = ids.ne(0).long()
        result = packed.model(input_ids=ids, attention_mask=mask)
        expected = loaded.model(input_ids=ids, attention_mask=mask)
        for field in ("last_hidden_state", "text_embeds" if projected else "pooler_output"):
            torch.testing.assert_close(result[field], expected[field], atol=0, rtol=0)
        pooled = result.last_hidden_state[[0, 1], [3, 2]]
        if projected:
            torch.testing.assert_close(packed.model.text_projection.weight, native.text_projection.weight.bfloat16())
            torch.testing.assert_close(result.text_embeds, packed.model.text_projection(pooled))
        else:
            torch.testing.assert_close(result.pooler_output, pooled)


def test_clip_text_rejects_mismatched_architecture():
    from gptqmodel.models.auto import select_model_definition
    from gptqmodel.models.ports.native.clip.configuration_clip import CLIPTextConfig

    config = CLIPTextConfig(architectures=["CLIPVisionModelWithProjection"])
    with pytest.raises(ValueError, match="require CLIPTextModel"):
        select_model_definition(config.model_type, config)
