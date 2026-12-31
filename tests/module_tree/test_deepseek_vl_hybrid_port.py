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
    SDPAttn,
)
from gptqmodel.models.definitions.deepseek_vl_hybrid import DeepSeekVLHybridQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.deepseek_vl_hybrid.checkpoint import normalize_checkpoint
from gptqmodel.models.ports.deepseek_vl_hybrid.configuration import DeepseekVLHybridConfig
from gptqmodel.models.ports.deepseek_vl_hybrid.modeling import DeepseekVLHybridForConditionalGeneration
from gptqmodel.models.ports.deepseek_vl_hybrid.processing import DeepseekVLHybridImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from tests.tiny_tokenizer import write_tiny_tokenizer


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "deepseek_vl_hybrid"
_PROJECTIONS = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down")
_EMBEDDING = "model.language_model.token_embedding.weight"
_SAM_KEY = "model.high_res_vision_model.layers.0.self_attn.fused_qkv.weight"
_RELEASED_SAM_KEY = "model.high_res_vision_model.vision_encoder.layers.0.attn.qkv.weight"


def _options():
    return {
        "image_token_id": 127, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        "vision_config": {
            "model_type": "siglip_vision_model", "image_size": 16, "patch_size": 4, "hidden_size": 16,
            "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "vision_use_head": False,
        },
        "high_res_vision_config": {
            "model_type": "sam_vision_model", "image_size": 20, "patch_size": 4, "hidden_size": 16,
            "output_channels": 4, "num_hidden_layers": 3, "num_attention_heads": 2, "mlp_dim": 32,
            "global_attn_indexes": [1], "window_size": 3,
        },
        "text_config": {
            "model_type": "llama", "vocab_size": 128, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 2,
            "max_position_embeddings": 128, "pad_token_id": 0,
        },
    }


def test_published_tensor_schema_and_decoder_plan():
    with torch.device("meta"):
        model = DeepseekVLHybridForConditionalGeneration(DeepseekVLHybridConfig.load(_RELEASE))
    schema = {key: list(value.shape) for key, value in model.state_dict().items()}
    assert len(schema) == 854
    assert hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest() == "11cda1204fc77e35528ce535dd6b9906b840be96dde3f7c2e1aefc289e4d8cf3"
    plan = ModulePlan.from_tree(DeepSeekVLHybridQModel.module_tree)
    assert sum(plan.find(part).quantize and f"model.language_model.layers.{layer}.{part}.weight" in schema
               for layer in range(30) for part in _PROJECTIONS) == 210
    assert plan.find("self_attn.q.unowned") is None
    assert DeepSeekVLHybridQModel.awq_fold_declarations(None, model.model.language_model.layers[0]) == []


@torch.inference_mode()
def test_hybrid_matches_reference_and_cached_generation():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = _options()
    with torch.random.fork_rng():
        torch.manual_seed(9)
        oracle = reference.DeepseekVLHybridForConditionalGeneration(
            reference.DeepseekVLHybridConfig(**options, attn_implementation="eager")
        ).eval()
        oracle.model.high_res_vision_alpha.fill_(0.375)
    native = DeepseekVLHybridForConditionalGeneration(DeepseekVLHybridConfig(**options, attn_implementation="eager")).eval()
    native.load_state_dict(normalize_checkpoint(oracle.state_dict()), strict=True)

    pixels = torch.linspace(-1.0, 1.0, 2 * 3 * 16 ** 2).reshape(2, 3, 16, 16)
    high_res = torch.linspace(1.0, -1.0, 2 * 3 * 20 ** 2).reshape(2, 3, 20, 20)
    views = {"pixel_values": pixels, "high_res_pixel_values": high_res}
    image_features = native.get_image_features(**views)
    reference_features = oracle.model.get_image_features(**views)
    for field in ("last_hidden_state", "high_res_vision_last_hidden_state", "pooler_output"):
        torch.testing.assert_close(image_features[field], reference_features[field])
    assert image_features.high_res_vision_hidden_states[0] is None
    assert image_features.high_res_vision_hidden_states[2] is not None
    assert image_features.high_res_vision_hidden_states[3] is None
    selected = native.get_image_features(**views, output_hidden_states=[-1])
    torch.testing.assert_close(selected.pooler_output, image_features.pooler_output)
    assert selected.high_res_vision_hidden_states[-1] is not None
    ids = torch.tensor([[1, *([127] * 16), 5, 8], [0, *([127] * 16), 7, 9]])
    mask = ids.ne(0).long()
    prompt = {"input_ids": ids, "attention_mask": mask, **views}
    full = native(**prompt, use_cache=False).logits
    torch.testing.assert_close(full, oracle(**prompt, use_cache=False).logits)
    prefill = native(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], **views, use_cache=True)
    last = native(input_ids=ids[:, -1:], attention_mask=mask, cache=prefill.cache).logits
    torch.testing.assert_close(last, full[:, -1:])
    precomputed = native(input_ids=ids, attention_mask=mask, mm_encoder_outputs={"image": image_features}).logits
    torch.testing.assert_close(precomputed, full)
    generated = native.generate(**prompt, max_new_tokens=3, do_sample=False, use_cache=True)
    for model in (oracle, native):
        torch.testing.assert_close(generated, model.generate(**prompt, max_new_tokens=3, do_sample=False, use_cache=False))
    with pytest.raises(ValueError, match="requires both image resolutions"):
        native(input_ids=ids, pixel_values=pixels)
    with pytest.raises(ValueError, match="requires both image resolutions"):
        native.generate(input_ids=ids, high_res_pixel_values=high_res, max_new_tokens=1)
    with pytest.raises(ValueError, match="Image feature count"):
        native(input_ids=ids[:, 2:], **views)


@torch.inference_mode()
def test_hybrid_sam_switches_attention_backend_after_construction():
    model = DeepseekVLHybridForConditionalGeneration(
        DeepseekVLHybridConfig(**_options(), attn_implementation="eager"),
    ).eval()
    sam = model.model.high_res_vision_model
    attn = sam.layers[0].self_attn
    width = sam.config.hidden_size
    features = torch.linspace(-1.0, 1.0, 4 * width).reshape(1, 2, 2, width)
    eager, weights = attn(features)
    assert weights is not None

    model.set_attn_implementation("sdpa")
    sdpa, weights = attn(features)
    assert weights is None
    torch.testing.assert_close(sdpa, eager)

    model.set_attn_implementation("eager")
    restored, weights = attn(features)
    assert weights is not None
    torch.testing.assert_close(restored, eager, atol=0, rtol=0)


def test_preprocessing_carries_sam_padding_into_siglip_view():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    images = [Image.new("RGB", (7, 30), "red"), Image.new("RGB", (31, 11), "green")]
    options = {"size": {"height": 16, "width": 16}, "high_res_size": {"height": 20, "width": 20},
               "min_size": 3, "image_mean": [0.5] * 3, "image_std": [0.5] * 3, "resample": 2}
    expected = reference.DeepseekVLHybridImageProcessor(**options)(images, return_tensors="pt")
    actual = DeepseekVLHybridImageProcessor(**options)(images, return_tensors="pt")
    for name in ("pixel_values", "high_res_pixel_values"):
        torch.testing.assert_close(actual[name], expected[name], atol=0, rtol=0)
    torch.testing.assert_close(actual.pixel_values[0, :, 0, 0], torch.tensor([-0.04313725, -0.09019608, -0.18431373]))


def _write_fixture(path, image_size):
    config = DeepseekVLHybridConfig(**_options(), auto_map={"AutoModel": "unknown.External"})
    model = DeepseekVLHybridForConditionalGeneration(config).eval()
    weights = model.state_dict()
    weights["lm_head.weight"] = weights[_EMBEDDING].clone()
    weights["lm_head.weight"][0, 0] = 0.125
    weights[_EMBEDDING][0, 0] = -0.125
    weights[_SAM_KEY].flatten()[0] = 0.0625
    weights[_RELEASED_SAM_KEY] = weights.pop(_SAM_KEY)
    weights["model.high_res_vision_alpha"].fill_(0.375)
    model.save(path, state_dict=weights, save_original_format=False)
    geometry = {"height": image_size, "width": image_size}
    DeepseekVLHybridImageProcessor(size=geometry, high_res_size={"height": 20, "width": 20}, min_size=3).save(path)
    write_tiny_tokenizer(path, vocab_size=32)
    tokenizer_file = path / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    tokenizer.add_tokens([f"<unused{index}>" for index in range(127 - tokenizer.get_vocab_size())])
    tokenizer.add_special_tokens(["<image_placeholder>"])
    assert tokenizer.token_to_id("<image_placeholder>") == 127
    tokenizer.save(str(tokenizer_file))
    tokenizer_config = path / "tokenizer_config.json"
    saved = json.loads(tokenizer_config.read_text())
    saved["extra_special_tokens"] = {"image_token": "<image_placeholder>"}
    tokenizer_config.write_text(json.dumps(saved))
    options = {"processor_class": "DeepseekVLHybridProcessor", "num_image_tokens": 16}
    (path / "processor_config.json").write_text(json.dumps(options))
    (path / "chat_template.jinja").write_text("<image_placeholder> color shape{% if add_generation_prompt %} answer{% endif %}")


def _prepare(processor, color):
    image = Image.new("RGB", (7, 28), color)
    data = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "Color?"}]}]
    return processor.apply_chat_template(data, tokenize=True, add_generation_prompt=True,
                                         return_tensors="pt", return_dict=True)


@pytest.mark.parametrize("quantizer,offload,device", [
    (GPTQConfig, True, "cpu"),
    (AWQConfig, False, "cpu"),
    pytest.param(
        GPTQConfig, True, "cuda:0",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required to verify lazy placement"),
    ),
])
def test_nested_checkpoint_round_trip_preserves_distinct_head_and_sam_weights(tmp_path, quantizer, offload, device):
    folder = "releases/small"
    source = tmp_path / folder
    _write_fixture(tmp_path, image_size=12)
    _write_fixture(source, image_size=16)
    config = quantizer(bits=4, group_size=16, placement=PlacementConfig(device=device), offload=OffloadConfig(enabled=offload), fallback=None)
    args = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH, 'attn': SDPAttn()}
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(offline=True, subfolder=folder), quantization=config, **args)
    direct = DeepSeekVLHybridQModel.loader.load_processor(source, local_files_only=True)
    rows = [_prepare(wrapper.processor, color) for color in ("purple", "orange")]
    assert rows[0].pixel_values.shape == (1, 3, 16, 16)
    assert rows[0].high_res_pixel_values.shape == (1, 3, 20, 20)
    assert rows[0].input_ids.eq(127).sum().item() == 16
    torch.testing.assert_close(dict(rows[0]), dict(_prepare(direct, "purple")))
    if offload:
        owner = _SAM_KEY.removesuffix(".weight")
        assert wrapper.checkpoint_source.resolve_tensor_source(owner, "weight")[0] == _RELEASED_SAM_KEY
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapper.save(output)
    packed = GPTQModel.load(output, placement=PlacementConfig(device=device), hub=HubConfig(offline=True), **args)
    expected = {f"model.language_model.layers.{i}.{part}" for i in range(2) for part in _PROJECTIONS}
    assert {name for name, layer in packed.model.named_modules() if isinstance(layer, BaseQuantLinear)} == expected
    assert packed.model.get_parameter(_EMBEDDING)[0, 0].item() == -0.125
    assert packed.model.lm_head.weight[0, 0].item() == 0.125
    assert packed.model.get_parameter(_SAM_KEY).flatten()[0].item() == 0.0625
    assert packed.model.model.high_res_vision_alpha.item() == 0.375
    batch = _prepare(packed.processor, "purple")
    torch.testing.assert_close(dict(batch), dict(rows[0]))
    with torch.inference_mode():
        result = packed.generate(**batch.to(device), max_new_tokens=3, do_sample=False)
    assert result.size(1) > batch.input_ids.size(1)
