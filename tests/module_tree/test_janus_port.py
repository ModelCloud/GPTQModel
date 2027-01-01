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
from gptqmodel.models.definitions.janus import JanusQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.janus.checkpoint import normalized_state
from gptqmodel.models.ports.janus.configuration import JanusConfig
from gptqmodel.models.ports.janus.modeling import JanusForConditionalGeneration
from gptqmodel.models.ports.janus.processing import JanusImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from tests.tiny_tokenizer import write_tiny_tokenizer


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "janus"
_PARTS = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down")
_VISION_WEIGHT = "model.vision_tower.embeddings.patch_embedding.weight"
_IMAGE_TOKEN = "<image_placeholder>"
_IMAGE_START = "<begin_of_image>"
_IMAGE_END = "<end_of_image>"


def _options():
    return {
        "image_token_id": 63, "bos_token_id": 0, "pad_token_id": 0, "eos_token_id": 2,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "llama", "vocab_size": 64, "hidden_size": 64, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "pad_token_id": 0,
        },
        "vision_config": {
            "hidden_size": 32, "projection_dim": 64, "image_size": 32, "patch_size": 16,
            "num_hidden_layers": 2, "num_attention_heads": 4, "attention_bias": False,
        },
    }


def test_janus_release_inventory_and_decoder_plan():
    with torch.device("meta"):
        model = JanusForConditionalGeneration(JanusConfig.load(_RELEASE, local_files_only=True))
    weights = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert len(weights) == 612
    digest = hashlib.sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest()
    assert digest == "e1914e1d0a8627abdf34af2441984612abd954071dc4e4f736acf8f62f4251d5"
    assert weights["lm_head.weight"] == weights["model.language_model.token_embedding.weight"]
    assert model.get_input_embeddings().weight is not model.get_output_embeddings().weight
    plan = ModulePlan.from_tree(JanusQModel.module_tree)
    for layer in model.model.language_model.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == set(_PARTS)
        assert all("!" in plan.find(name).flags for name in owners - set(_PARTS))
        assert JanusQModel.awq_fold_declarations(None, layer) == []


@torch.inference_mode()
def test_janus_mixed_media_cache_and_reference():
    hf = pytest.importorskip("transformers", minversion="5.26")
    options = _options()
    oracle_config = hf.JanusConfig(
        **options, attn_implementation="eager", vq_config={
            "base_channels": 32, "channel_multiplier": [1], "latent_channels": 32,
            "num_embeddings": 32, "projection_dim": 64, "image_token_embed_dim": 64,
        },
    )
    oracle = hf.JanusForConditionalGeneration(oracle_config).eval()
    native = JanusForConditionalGeneration(JanusConfig(**options, attn_implementation="eager")).eval()
    native.load_state_dict(normalized_state(oracle.state_dict()), strict=True)

    image = Image.new("RGB", (19, 41), color=(173, 81, 44))
    processing = {"size": {"height": 32, "width": 32}, "min_size": 4}
    pixels = JanusImageProcessor(**processing)(image, return_tensors="pt").pixel_values
    reference_pixels = hf.JanusImageProcessor(
        **processing, image_mean=[0.5] * 3, image_std=[0.5] * 3, background_color=[127] * 3,
    )(image, return_tensors="pt").pixel_values
    torch.testing.assert_close(pixels, reference_pixels, atol=0, rtol=0)
    ids = torch.tensor([[3, 63, 63, 63, 63, 8, 11], [0, 0, 3, 12, 15, 10, 11]])
    mask = ids.ne(0)
    prompt = {"input_ids": ids, "attention_mask": mask, "pixel_values": pixels}
    actual = native(**prompt, use_cache=False)
    expected = oracle(**prompt, use_cache=False)
    torch.testing.assert_close(actual.image_outputs.pooler_output, expected.image_outputs.pooler_output)
    torch.testing.assert_close(actual.logits[mask], expected.logits[mask])
    prefill = native(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], pixel_values=pixels, use_cache=True)
    tail = native(input_ids=ids[:, -1:], attention_mask=mask, cache=prefill.cache, use_cache=True)
    torch.testing.assert_close(actual.logits[:, -1:], tail.logits)

    features = native.get_image_features(pixels)
    cached_media = native(input_ids=ids, attention_mask=mask, mm_encoder_outputs={"image": features})
    torch.testing.assert_close(actual.logits, cached_media.logits)
    with pytest.raises(ValueError, match="Image feature count"):
        native(input_ids=ids[:, 2:], attention_mask=mask[:, 2:], pixel_values=pixels)
    with pytest.raises(ValueError, match="supports text generation"):
        native.generate(**prompt, generation_mode="image")
    settings = {"max_new_tokens": 3, "do_sample": False}
    torch.testing.assert_close(native.generate(**prompt, **settings), oracle.generate(**prompt, **settings))


def _fixture(path, *, geometry):
    native = JanusForConditionalGeneration(JanusConfig(**_options())).eval()
    weights = native.state_dict()
    weights[_VISION_WEIGHT].flatten()[0] = 0.0625
    canonical = "model.language_model.layers.0.self_attn.q.weight"
    weights["model.language_model.layers.0.self_attn.q_proj.weight"] = weights.pop(canonical)
    weights["model.generation_embeddings.weight"] = torch.zeros(1)
    native.save(path, state_dict=weights, save_original_format=False)

    JanusImageProcessor(size={"height": geometry, "width": geometry}, min_size=4).save(path)
    write_tiny_tokenizer(path, vocab_size=32)
    tokenizer_path = path / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.add_tokens([f"<unused{index}>" for index in range(61 - tokenizer.get_vocab_size())])
    tokenizer.add_special_tokens([_IMAGE_START, _IMAGE_END, _IMAGE_TOKEN])
    assert tokenizer.token_to_id(_IMAGE_TOKEN) == 63
    tokenizer.save(str(tokenizer_path))
    config_path = path / "tokenizer_config.json"
    data = json.loads(config_path.read_text())
    data.update(extra_special_tokens={"image_token": _IMAGE_TOKEN, "boi_token": _IMAGE_START, "eoi_token": _IMAGE_END})
    config_path.write_text(json.dumps(data))
    (path / "processor_config.json").write_text(json.dumps({"processor_class": "JanusProcessor", "num_image_tokens": 4}))
    (path / "chat_template.jinja").write_text("{% for message in messages %}<image_placeholder> color shape{% endfor %}")


def _batch(processor, color):
    image = Image.new("RGB", (31, 15), color)
    messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "Color?"}]}]
    return processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    )


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_janus_nested_calibration_and_packed_reload(tmp_path, quantizer):
    folder = "releases/small"
    source = tmp_path / folder
    _fixture(tmp_path, geometry=64)
    _fixture(source, geometry=32)
    quant = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=True), fallback=None)
    options = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH, 'attn': SDPAttn()}
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(offline=True, subfolder=folder), quantization=quant, **options)
    rows = [_batch(wrapper.processor, color) for color in ("purple", "orange")]
    direct = JanusQModel.loader.load_processor(source, local_files_only=True)
    torch.testing.assert_close(dict(rows[0]), dict(_batch(direct, "purple")))
    assert rows[0].input_ids.eq(63).sum().item() == 4
    assert rows[0].pixel_values.shape == (1, 3, 32, 32)
    with pytest.raises(ValueError, match="supports text generation"):
        wrapper.processor(text="color", generation_mode="image")
    owner = "model.language_model.layers.0.self_attn.q"
    assert wrapper.checkpoint_source.resolve_tensor_source(owner, "weight")[0].endswith(".self_attn.q_proj.weight")
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    wrapper.save(destination)
    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    expected = {f"model.language_model.layers.{i}.{leaf}" for i in range(2) for leaf in _PARTS}
    assert {name for name, layer in packed.model.named_modules() if isinstance(layer, BaseQuantLinear)} == expected
    assert packed.model.get_input_embeddings().weight is not packed.model.get_output_embeddings().weight
    assert packed.model.get_parameter(_VISION_WEIGHT).flatten()[0].item() == 0.0625
    held_out = _batch(packed.processor, "green")
    with torch.inference_mode():
        result = packed.generate(**held_out, max_new_tokens=3, return_dict_in_generate=True, output_scores=True)
    assert result.sequences.shape[1] > held_out.input_ids.shape[1]
    assert all(step.isfinite().all() for step in result.scores)


def test_janus_background_follows_configured_mean(tmp_path):
    options = {"image_mean": [0.2, 0.4, 0.6], "image_std": [0.5] * 3, "do_resize": False}
    image = Image.new("RGB", (8, 4), (51, 102, 153))
    JanusImageProcessor(**options).save(tmp_path)
    processor = JanusImageProcessor.load(tmp_path)
    pixels = processor(image, return_tensors="pt").pixel_values
    torch.testing.assert_close(pixels, torch.zeros(1, 3, 8, 8))
    explicit = JanusImageProcessor(**options, background_color=[0, 0, 0])
    border = explicit(image, return_tensors="pt").pixel_values[0, :, 0, 0]
    torch.testing.assert_close(border, torch.tensor([-0.4, -0.8, -1.2]))
