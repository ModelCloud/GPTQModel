# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest
import torch
from torch.nn import functional as F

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
from gptqmodel.models.definitions.vipllava import VipLlavaQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.models.ports.vipllava.configuration import VipLlavaConfig
from gptqmodel.models.ports.vipllava.modeling import VipLlavaForConditionalGeneration
from tests.tiny_tokenizer import write_tiny_tokenizer


def test_released_geometry_and_decoder_plan():
    release = {
        "model_type": "vipllava", "projector_layernorm": False, "vision_feature_layer": -2,
        "text_config": {"model_type": "llama", "vocab_size": 32064, "rms_norm_eps": 1e-5},
    }
    config = VipLlavaConfig.from_dict(release)
    assert config.vision_feature_layer == [-2, -5, -8, -11, 6]
    assert VipLlavaConfig.from_dict(config.to_dict()).vision_feature_layer == config.vision_feature_layer
    assert VipLlavaConfig.from_dict({**release, "vision_feature_layers": [-2, 3]}).vision_feature_layer == [-2, 3]
    assert ModelConfig.build("vipllava").vision_feature_layer == [-2, -5, -8, -11, 6]
    assert ModelConfig.build("vipllava", vision_feature_layer=-2).vision_feature_layer == -2
    with torch.device("meta"):
        model = VipLlavaForConditionalGeneration(config)
    shapes = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "f0d1332fc187ff4abb43868a2e566a621b1a1aafa18ca0b46b5f52419fcfc270"
    )
    plan = ModulePlan.from_tree(VipLlavaQModel.module_tree)
    owners = {key.rsplit(".", 1)[0] for key in model.model.language_model.layers[0].state_dict()}
    dense = {"input_layernorm", "post_attn_layernorm"}
    packed = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
    assert owners == dense | packed
    assert all(plan.find(name).quantize for name in packed)
    assert all(not plan.find(name).quantize for name in dense)
    assert plan.find("self_attn.q.extra") is None


@pytest.fixture
def checkpoint(tmp_path):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.native.clip.image_processing_clip import CLIPImageProcessor
    from gptqmodel.models.ports.native.llava.processing_llava import LlavaProcessor

    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["what is in the red box"])
    tokenizer = TokenizersBackend.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    config = VipLlavaConfig(
        vision_feature_layer=[-1, 0, -2],
        vision_config={
            "model_type": "clip_vision_model", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "patch_size": 4, "image_size": 16,
        },
        text_config={
            "model_type": "llama", "vocab_size": len(tokenizer), "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 128,
            "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id,
        },
        image_token_index=tokenizer.convert_tokens_to_ids("<image>"),
        image_seq_length=16,
    )
    processor = LlavaProcessor(
        CLIPImageProcessor(size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16}),
        tokenizer, patch_size=4, vision_feature_select_strategy="default", num_additional_image_tokens=1,
    )
    processor.save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(818)
        model = VipLlavaForConditionalGeneration(config).eval()
    with torch.no_grad():
        norm = model.model.multi_modal_projector.input_layernorm
        norm.weight.copy_(torch.linspace(0.4, 1.2, 96))
        norm.bias.copy_(torch.linspace(-0.2, 0.3, 96))
    state = dict(model.state_dict())
    for name in ("weight", "bias"):
        state[f"multi_modal_projector.projector_layernorm.{name}"] = state.pop(
            f"model.multi_modal_projector.input_layernorm.{name}"
        )
    model.save(tmp_path, state_dict=state)
    return model


def pixels():
    return torch.arange(3 * 21 * 26).reshape(3, 21, 26).remainder(235).to(torch.uint8)


@torch.no_grad()
def test_projection_uses_ordered_layers_and_released_norm(tmp_path, checkpoint):
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    assert isinstance(wrapper, VipLlavaQModel)
    model = wrapper.model
    batch = wrapper.processor(images=pixels(), text="<image>what is in the red box", return_tensors="pt")
    assert batch.input_ids.eq(model.config.image_token_id).sum().item() == 16
    features = model.get_image_features(batch.pixel_values).pooler_output[0]
    states = checkpoint.model.vision_tower(batch.pixel_values, output_hidden_states=True).hidden_states
    merged = torch.cat([states[-1][0, 1:], states[0][0, 1:], states[-2][0, 1:]], dim=-1)
    projector = checkpoint.model.multi_modal_projector
    norm = projector.input_layernorm
    normalized = F.layer_norm(merged, (96,), norm.weight, norm.bias, eps=checkpoint.config.projector_layernorm_eps)
    expected = F.linear(F.gelu(F.linear(normalized, projector.linear_1.weight, projector.linear_1.bias)),
                        projector.linear_2.weight, projector.linear_2.bias)
    torch.testing.assert_close(features, expected)
    cached = model.generate(**batch, max_new_tokens=3, do_sample=False, suppress_tokens=[2])
    torch.testing.assert_close(cached, model.generate(
        **batch, max_new_tokens=3, use_cache=False, do_sample=False, suppress_tokens=[2],
    ))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_packed_round_trip_with_image_processor(tmp_path, checkpoint, method):
    quantizer = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quantizer.fallback = None
    model = GPTQModel.load(tmp_path, quantization=quantizer, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    image_prompt = {"images": pixels(), "text": "<image>what is in the red box", "return_tensors": "pt"}
    batch = model.processor(**image_prompt)
    model.quantize(CalibrationConfig(dataset=[batch], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    path = tmp_path / "packed"
    model.save(path)
    restored = GPTQModel.load(path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    sample = restored.processor(**image_prompt)
    for key, value in batch.items():
        torch.testing.assert_close(sample[key], value)
    for layer in restored.model.model.language_model.layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 7
    original = checkpoint.model.multi_modal_projector.input_layernorm
    reloaded = restored.model.model.multi_modal_projector.input_layernorm
    torch.testing.assert_close(reloaded.weight, original.weight.bfloat16())
    torch.testing.assert_close(reloaded.bias, original.bias.bfloat16())
    assert restored.generate(**sample, max_new_tokens=2).shape[-1] > sample.input_ids.shape[-1]
