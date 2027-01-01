# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    ModelConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.lighton_ocr import LightOnOcrQModel
from gptqmodel.models.definitions.mistral3 import Mistral3GPTQ
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.lighton_ocr.configuration import LightOnOcrConfig
from gptqmodel.models.ports.lighton_ocr.modeling import LightOnOcrForConditionalGeneration
from gptqmodel.models.ports.runtime import TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


def test_legacy_architecture_and_released_plan():
    legacy = {"model_type": "mistral3", "architectures": ["LightOnOCRForConditionalGeneration"]}
    assert local_model_loader_for_config(legacy) is LightOnOcrQModel.loader
    ordinary = {**legacy, "architectures": ["Mistral3ForConditionalGeneration"]}
    assert local_model_loader_for_config(ordinary) is Mistral3GPTQ.loader
    config = ModelConfig.build("lighton_ocr")
    assert isinstance(config, LightOnOcrConfig)
    assert LightOnOcrConfig.from_dict(legacy).to_dict()["model_type"] == "lighton_ocr"
    assert config.to_dict()["model_type"] == "lighton_ocr"
    with torch.device("meta"):
        model = LightOnOcrForConditionalGeneration(config)
    # The first release stores the output head. The second omits the tied duplicate.
    shapes = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "1bc14705030355ac0f90d44a1ed9d63335d82f772453781832c9342e93f5cb70"
    )
    shapes.pop("lm_head.weight")
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "40d9808d777964315067a0cfbfdd7d60b877bd2570aa85f26fbf1d02a88b0f35"
    )
    plan = ModulePlan.from_tree(LightOnOcrQModel.module_tree)
    owners = {key.rsplit(".", 1)[0] for key in model.model.language_model.layers[0].state_dict()}
    dense = {"input_layernorm", "post_attn_layernorm", "self_attn.q_norm", "self_attn.k_norm"}
    packed = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
    assert owners == dense | packed
    assert all(plan.find(name).quantize for name in packed)
    assert all(not plan.find(name).quantize for name in dense)
    assert plan.find("self_attn.q.extra") is None


@pytest.fixture
def checkpoint(tmp_path):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.lighton_ocr.processing import LightOnOcrProcessor
    from gptqmodel.models.ports.native.pixtral.image_processing_pixtral import PixtralImageProcessor

    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["read this page"])
    tokenizer = TokenizersBackend.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    tokenizer.padding_side = "left"
    vision_config = {
        "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "patch_size": 4, "image_size": 64, "hidden_act": "silu",
    }
    text_config = {
        "vocab_size": len(tokenizer), "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "max_position_embeddings": 256,
        "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id,
    }
    config = LightOnOcrConfig(
        vision_config=vision_config, text_config=text_config, image_token_index=tokenizer.convert_tokens_to_ids("<image>"),
    )
    processor = LightOnOcrProcessor(
        PixtralImageProcessor(patch_size=4, size={"longest_edge": 64}),
        tokenizer, patch_size=4, image_token="<image>",
    )
    processor.save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(112)
        model = LightOnOcrForConditionalGeneration(config).eval()
    weights = dict(model.state_dict())
    for native, released in (
        ("model.vision_tower.transformer.layers.0.mlp.up.weight",
         "model.vision_encoder.transformer.layers.0.feed_forward.up_proj.weight"),
        ("model.vision_tower.transformer.layers.1.self_attn.k.weight",
         "model.vision_encoder.transformer.layers.1.attention.k_proj.weight"),
        ("model.multi_modal_projector.patch_merger.merging_layer.weight",
         "model.vision_projection.patch_merger.merging_layer.weight"),
        ("model.language_model.layers.0.self_attn.q.weight", "model.language_model.layers.0.self_attn.q_proj.weight"),
    ):
        weights[released] = weights.pop(native)
    model.save(tmp_path, state_dict=weights)
    config_path = tmp_path / "config.json"
    payload = json.loads(config_path.read_text())
    payload.update(model_type="mistral3", architectures=["LightOnOCRForConditionalGeneration"])
    config_path.write_text(json.dumps(payload))
    return model


def pixels(height, width):
    return torch.arange(3 * height * width).reshape(3, height, width).remainder(235).to(torch.uint8)


@torch.no_grad()
def test_two_unequal_pages_do_not_share_vision_attention(tmp_path, checkpoint):
    assert isinstance(ModelConfig.load(tmp_path), LightOnOcrConfig)
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    assert isinstance(wrapper, LightOnOcrQModel)
    processor, model = wrapper.processor, wrapper.model
    images = [pixels(33, 46), pixels(56, 30)]
    texts = ["<image>read this page"] * 2
    batch = processor(images=images, text=texts, padding=True, padding_side="left")
    assert batch.image_sizes.tolist() == [[36, 48], [56, 32]]
    assert batch.input_ids.eq(model.config.image_token_id).sum(dim=-1).tolist() == [24, 28]
    joint = model.get_image_features(batch.pixel_values, batch.image_sizes).pooler_output
    native_logits = model(**batch, use_cache=False).logits
    torch.testing.assert_close(native_logits, checkpoint(**batch, use_cache=False).logits)
    for image, text, projection in zip(images, texts, joint, strict=True):
        single = processor(images=image, text=text)
        alone = model.get_image_features(single.pixel_values, single.image_sizes).pooler_output[0]
        torch.testing.assert_close(projection, alone, atol=5e-6, rtol=1e-5)
    tokens = model.generate(**batch, max_new_tokens=3, do_sample=False)
    torch.testing.assert_close(tokens, model.generate(**batch, max_new_tokens=3, do_sample=False, use_cache=False))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@torch.no_grad()
def test_lighton_ocr_packs_and_preserves_processor(tmp_path, checkpoint, method):
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        config.fallback = None
    wrapper = GPTQModel.load(tmp_path, quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    pixels_and_prompt = {"images": pixels(36, 44), "text": "<image>read this page"}
    data = wrapper.processor(**pixels_and_prompt)
    wrapper.quantize(CalibrationConfig(dataset=[data], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapper.save(output)
    restored = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    reprocessed = restored.processor(**pixels_and_prompt)
    for key in ("pixel_values", "image_sizes", "input_ids"):
        torch.testing.assert_close(reprocessed[key], data[key])
    for layer in restored.model.model.language_model.layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 7
    torch.testing.assert_close(restored.model.model.vision_tower.patch_conv.weight,
                               checkpoint.model.vision_tower.patch_conv.weight.bfloat16())
    assert restored.generate(**reprocessed, max_new_tokens=2).shape[-1] > reprocessed.input_ids.shape[-1]
