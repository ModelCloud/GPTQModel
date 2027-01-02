# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.fastvlm import FastVlmQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.fastvlm.configuration import FastVlmConfig
from gptqmodel.models.ports.fastvlm.modeling import FastVlmForConditionalGeneration
from gptqmodel.models.ports.native.clip.image_processing_clip import CLIPImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping
from tests.tiny_tokenizer import write_tiny_tokenizer


_RELEASE_CONFIG = Path(__file__).parents[1] / "fixtures" / "ports" / "fastvlm" / "config.json"
_STEM = "model.vision_tower.timm_model.stem.0.reparam_conv.weight"
_PARTS = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down")


def _options():
    return {
        "image_token_index": 63, "image_seq_length": 4, "pad_token_id": 0, "eos_token_id": 2,
        "vision_config": {
            "model_type": "timm_wrapper", "architecture": "fastvit_mci3", "hidden_size": 64, "label_names": [],
            "model_args": {"inference_mode": True, "layers": (1, 1, 1, 1, 1),
                           "embed_dims": (16, 16, 16, 32, 32), "mlp_ratios": (2, 2, 2, 2, 2)},
        },
        "text_config": {
            "model_type": "qwen2", "vocab_size": 64, "hidden_size": 64, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
            "max_position_embeddings": 64, "tie_word_embeddings": True,
        },
    }


def _schema(model):
    return {k: list(v.shape) for k, v in model.state_dict().items()}


def test_published_fastvlm_inventory_and_plan():
    with torch.device("meta"):
        model = FastVlmForConditionalGeneration(FastVlmConfig.load(_RELEASE_CONFIG.parent))
    schema = _schema(model)
    assert len(schema) == 923
    # The published inventory resolves all 922 weights and buffers. Its
    # omitted LM head shares the token embedding weight.
    assert schema.pop("lm_head.weight") == schema["model.language_model.token_embedding.weight"]
    # The native Qwen2 decoder uses post_attn_layernorm for the checkpoint post_attention_layernorm.
    assert all(f"model.language_model.layers.{i}.post_attn_layernorm.weight" in schema for i in range(24))
    published = {k.replace(".post_attn_layernorm.", ".post_attention_layernorm."): v for k, v in schema.items()}
    assert hashlib.sha256(json.dumps(published, sort_keys=True).encode()).hexdigest() == "07283674a321085ede81f59c96d332968b8585d61e24433ee947144b6dc16888"
    plan = ModulePlan.from_tree(FastVlmQModel.module_tree)
    assert sum(
        1 for i in range(24) for part in _PARTS
        if f"model.language_model.layers.{i}.{part}.weight" in schema and plan.find(part).quantize
    ) == 168
    assert FastVlmQModel.awq_fold_declarations(None, model.model.language_model.layers[0]) == []


@torch.inference_mode()
def test_fastvlm_spatial_tokens_and_cached_generation():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    pytest.importorskip("timm", reason="Only the Transformers FastVLM oracle uses timm")
    options = _options()
    with torch.random.fork_rng():
        torch.manual_seed(5)
        oracle = reference.FastVlmForConditionalGeneration(
            reference.FastVlmConfig(**options, attn_implementation="eager")
        ).eval()
    native = FastVlmForConditionalGeneration(FastVlmConfig(**options, attn_implementation="eager")).eval()
    weights = oracle.state_dict()
    mapping = native_checkpoint_key_mapping(set(native.state_dict()), weights, base_model_prefix="model")
    native.load_state_dict({mapping.get(k, k): v for k, v in weights.items()}, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 3 * 128 * 128).reshape(2, 3, 128, 128)
    native_features = native.get_image_features(pixels)

    with pytest.raises(ValueError, match="full final vision feature map"):
        native.get_image_features(pixels, vision_feature_select_strategy="default")
    oracle_features = oracle.get_image_features(pixels)
    torch.testing.assert_close(native_features.last_hidden_state, oracle_features.last_hidden_state)
    torch.testing.assert_close(native_features.pooler_output, oracle_features.pooler_output)
    image_slots = [63] * native_features.pooler_output.size(1)
    ids = torch.tensor([[1, *image_slots, 5, 8], [0, *image_slots, 7, 9]])
    mask = ids.ne(0).long()
    prompt = {"input_ids": ids, "pixel_values": pixels, "attention_mask": mask}
    full = native(**prompt, use_cache=False).logits
    torch.testing.assert_close(full, oracle(**prompt, use_cache=False).logits)
    prefill = native(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], pixel_values=pixels, use_cache=True)
    continuation = native(input_ids=ids[:, -1:], attention_mask=mask, cache=prefill.cache)
    torch.testing.assert_close(full[:, -1:], continuation.logits)
    precomputed = native(input_ids=ids, attention_mask=mask, mm_encoder_outputs={"image": native_features})
    torch.testing.assert_close(full, precomputed.logits)
    with pytest.raises(ValueError, match="Image feature count"):
        native(input_ids=ids[:, 2:], attention_mask=mask[:, 2:], pixel_values=pixels)
    settings = {"max_new_tokens": 4, "do_sample": False}
    generated = native.generate(**prompt, use_cache=True, **settings)
    torch.testing.assert_close(generated, native.generate(**prompt, use_cache=False, **settings))
    torch.testing.assert_close(generated, oracle.generate(**prompt, **settings))


def _fixture(path, image_size=128):
    config = FastVlmConfig(**_options(), auto_map={"AutoModel": "unknown.External"})
    native = FastVlmForConditionalGeneration(config).eval()
    weights = native.state_dict()
    weights[_STEM].flatten()[0] = 0.0625
    native_key = "model.language_model.layers.0.self_attn.q.weight"
    weights["model.language_model.layers.0.self_attn.q_proj.weight"] = weights.pop(native_key)
    native.save(path, state_dict=weights, save_original_format=False)
    geometry = {"height": image_size, "width": image_size}
    CLIPImageProcessor(size=geometry, crop_size=geometry, do_convert_rgb=True).save(path)
    write_tiny_tokenizer(path, vocab_size=32)
    tokenizer_file = path / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.add_tokens([f"<unused{index}>" for index in range(63 - tokenizer.get_vocab_size())])
    tokenizer.add_special_tokens(["<image>"])
    assert tokenizer.token_to_id("<image>") == 63
    tokenizer.save(str(tokenizer_file))
    processor_config = {"processor_class": "LlavaProcessor", "patch_size": 64, "vision_feature_select_strategy": "full"}
    (path / "processor_config.json").write_text(json.dumps(processor_config))
    (path / "chat_template.jinja").write_text(
        "{% for message in messages %}<image> color shape{% endfor %}"
        "{% if add_generation_prompt %} answer{% endif %}"
    )


def _prepare(processor, color):
    picture = Image.new("RGB", (28, 51), color)
    conversation = [{"role": "user", "content": [{"type": "image", "image": picture}, {"type": "text", "text": "Color?"}]}]
    return processor.apply_chat_template(
        conversation, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    )


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_fastvlm_nested_assets_and_checkpoint_round_trip(tmp_path, quantizer):
    folder = "releases/small"
    source = tmp_path / folder
    _fixture(tmp_path, image_size=64)
    _fixture(source)
    config = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=True), fallback=None)
    args = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH}
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder=folder, offline=True), quantization=config, **args)
    direct = FastVlmQModel.loader.load_processor(source, local_files_only=True)
    rows = [_prepare(wrapper.processor, color) for color in ("purple", "orange")]
    assert rows[0].pixel_values.shape == (1, 3, 128, 128)
    assert rows[0].pixel_values.dtype == torch.float32
    assert rows[0].input_ids.eq(63).sum().item() == 4
    torch.testing.assert_close(dict(rows[0]), dict(_prepare(direct, "purple")))
    owner = "model.language_model.layers.0.self_attn.q"
    assert wrapper.checkpoint_source.resolve_tensor_source(owner, "weight")[0].endswith(".self_attn.q_proj.weight")
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapper.save(output)
    packed = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **args)
    expected = {f"model.language_model.layers.{i}.{part}" for i in range(2) for part in _PARTS}
    assert {name for name, layer in packed.model.named_modules() if isinstance(layer, BaseQuantLinear)} == expected
    assert packed.model.get_input_embeddings().weight is packed.model.lm_head.weight
    assert packed.model.get_parameter(_STEM).flatten()[0].item() == 0.0625
    batch = _prepare(packed.processor, "purple")
    torch.testing.assert_close(dict(batch), dict(rows[0]))
    with torch.inference_mode():
        result = packed.generate(**batch, max_new_tokens=3)
    assert result.size(1) > batch.input_ids.size(1)
