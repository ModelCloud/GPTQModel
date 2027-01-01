# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw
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
from gptqmodel.models.definitions.pp_chart2table import PPChart2TableQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeProcessor
from gptqmodel.models.ports.pp_chart2table.configuration import PPChart2TableConfig
from gptqmodel.models.ports.pp_chart2table.modeling import PPChart2TableForConditionalGeneration
from gptqmodel.models.ports.pp_chart2table.processing import PPChart2TableImageProcessor, PPChart2TableProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping
from tests.tiny_tokenizer import write_tiny_tokenizer


def _options():
    return {
        "image_token_index": 63,
        "image_seq_length": 4,
        "pad_token_id": 0,
        "eos_token_id": 2,
        "vision_config": {
            "image_size": 32, "patch_size": 4, "hidden_size": 32, "mlp_dim": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "window_size": 3, "global_attn_indexes": [1],
            "output_channels": 8, "layer_norm_eps": 1e-5,
        },
        "text_config": {
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 96,
            "pad_token_id": 0,
        },
    }


def _chart(size=(31, 19), background="white"):
    image = Image.new("RGB", size, background)
    painter = ImageDraw.Draw(image)
    painter.rectangle((3, 9, 6, 15), fill=(32, 63, 99))
    painter.rectangle((7, 5, 11, 15), fill=(125, 140, 83))
    return image


def _conversation(image):
    return [{"role": "user", "content": [{"type": "image", "image": image}]}]


def _prepare(processor, conversation, **kwargs):
    return processor.apply_chat_template(conversation, tokenize=True, return_dict=True, return_tensors="pt",
                                         add_generation_prompt=True, processor_kwargs=kwargs)


def test_published_chart_tensor_inventory_and_plan():
    fixture = Path(__file__).resolve().parents[1] / "fixtures/ports/pp_chart2table/release_config.json"
    config = PPChart2TableConfig.from_dict(json.loads(fixture.read_text()))
    with torch.device("meta"):
        model = PPChart2TableForConditionalGeneration(config)
    tensors = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert model.get_input_embeddings().weight is model.lm_head.weight
    assert tensors.pop("model.language_model.token_embedding.weight") == tensors["lm_head.weight"]
    assert len(tensors) == 471
    assert hashlib.sha256(json.dumps(tensors, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == "8d7ae73d980fc1d60dea6adc6f02b3f01c36f32bf342327058dd40544b21b809"
    plan = ModulePlan.from_tree(PPChart2TableQModel.module_tree)
    for layer in model.model.language_model.layers:
        owners = {name.rpartition(".")[0] for name in layer.state_dict()}
        slots = [plan.find(owner) for owner in owners]
        assert all(slot is not None and (slot.quantize or "!" in slot.flags) for slot in slots)
        assert sum(slot.quantize for slot in slots) == 7


@torch.inference_mode()
def test_batched_pixels_vision_cache_and_precomputed_inputs_match_reference():
    transformers = pytest.importorskip("transformers")
    with torch.random.fork_rng():
        torch.manual_seed(45)
        reference = transformers.GotOcr2ForConditionalGeneration(
            transformers.PPChart2TableConfig(**_options(), attn_implementation="eager"),
        ).eval()
    native = PPChart2TableForConditionalGeneration(
        PPChart2TableConfig(**_options(), attn_implementation="eager"),
    ).eval()
    released = reference.state_dict()
    rename = native_checkpoint_key_mapping(native.state_dict().keys(), released.keys())
    mapped = {rename.get(name, name): value for name, value in released.items()}
    assert len(mapped) == len(released)
    native.load_state_dict(mapped, strict=True)
    images = [_chart(), _chart((19, 31), "gray")]
    size = {"height": 32, "width": 32}
    pixels = PPChart2TableImageProcessor(size=size)(images, return_tensors="pt").pixel_values
    expected_pixels = transformers.PPChart2TableImageProcessor(size=size)(images, return_tensors="pt").pixel_values
    torch.testing.assert_close(pixels, expected_pixels, atol=0, rtol=0)

    ids = torch.tensor([[1, 63, 63, 63, 63, 5, 8], [0, 63, 63, 63, 63, 7, 9]])
    mask = ids.ne(0).long()
    both = {"input_ids": ids, "attention_mask": mask}
    vision = native.get_image_features(pixels)
    oracle_vision = reference.get_image_features(pixels)
    torch.testing.assert_close(vision.pooler_output, oracle_vision.pooler_output)
    logits = native(**both, pixel_values=pixels, use_cache=False).logits
    torch.testing.assert_close(logits, reference(**both, pixel_values=pixels, use_cache=False).logits)
    torch.testing.assert_close(logits, native(**both, mm_encoder_outputs={"image": vision}, use_cache=False).logits)
    embedded = native.get_input_embeddings()(ids)
    torch.testing.assert_close(logits, native(inputs_embeds=embedded, attention_mask=mask,
                                              mm_encoder_outputs={"image": vision}, use_cache=False).logits)
    prefill = native(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], pixel_values=pixels, use_cache=True)
    continuation = native(input_ids=ids[:, -1:], attention_mask=mask, cache=prefill.cache)
    torch.testing.assert_close(logits[:, -1:], continuation.logits)
    assert continuation.cache.get_seq_length() == ids.shape[1]
    with pytest.raises(ValueError, match="Image feature count"):
        native(input_ids=ids[:, 2:], attention_mask=mask[:, 2:], pixel_values=pixels)

    opts = {**both, "pixel_values": pixels, "max_new_tokens": 4, "do_sample": False}
    generated = native.generate(**opts, use_cache=True)
    torch.testing.assert_close(generated, native.generate(**opts, use_cache=False))
    torch.testing.assert_close(generated, reference.generate(**opts, use_cache=True))


_VISION_QKV = "model.vision_tower.layers.0.self_attn.fused_qkv"
_RELEASED_VISION_QKV = "model.vision_tower.layers.0.attn.qkv.weight"


def _fixture(destination, width=32):
    config = PPChart2TableConfig(**_options(), auto_map={"AutoModel": "external.Unknown"})
    model = PPChart2TableForConditionalGeneration(config).eval()
    weights = model.state_dict()
    weights[_RELEASED_VISION_QKV] = weights.pop(f"{_VISION_QKV}.weight").fill_(0.0625)
    model.save(destination, state_dict=weights, save_original_format=False)
    PPChart2TableImageProcessor(size={"height": 32, "width": width}).save(destination)
    write_tiny_tokenizer(destination, vocab_size=32)
    tokenizer_file = destination / "tokenizer.json"
    backend = Tokenizer.from_file(str(tokenizer_file))
    backend.add_tokens([f"<unused{index}>" for index in range(63 - backend.get_vocab_size())])
    backend.add_special_tokens(["<imgpad>"])
    assert backend.token_to_id("<imgpad>") == 63
    backend.save(str(tokenizer_file))
    (destination / "chat_template.jinja").write_text(
        "{% for message in messages %}chart:<imgpad><imgpad><imgpad><imgpad>{% endfor %}"
        "{% if add_generation_prompt %} table:{% endif %}"
    )


@torch.inference_mode()
def test_nested_chart_assets_and_bfloat16_public_forward(tmp_path):
    _fixture(tmp_path, width=24)
    folder = "variants/chart"
    selected = tmp_path / folder
    _fixture(selected)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder=folder, offline=True), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16),
                             backend=BACKEND.TORCH, )
    processor = wrapper.processor
    assert isinstance(processor, PPChart2TableProcessor)
    assert isinstance(wrapper.model, PPChart2TableForConditionalGeneration)
    conversation = _conversation(_chart())
    direct = PPChart2TableQModel.loader.load_processor(selected, local_files_only=True)
    root = NativeProcessor.load(tmp_path, local_files_only=True)
    packed = _prepare(processor, [conversation, _conversation(_chart((19, 27)))], padding=True)
    one = _prepare(processor, conversation)
    assert one.pixel_values.shape[-2:] == (32, 32)
    assert _prepare(root, conversation).pixel_values.shape[-2:] == (32, 24)
    torch.testing.assert_close(one.pixel_values, _prepare(direct, conversation).pixel_values)
    torch.testing.assert_close(one.input_ids, _prepare(direct, conversation).input_ids)
    prompt = processor.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True)
    supplied = processor(images=_chart(), text=prompt, return_tensors="pt")
    torch.testing.assert_close(supplied.input_ids, one.input_ids)
    torch.testing.assert_close(supplied.pixel_values, one.pixel_values)
    with pytest.raises(ValueError, match="requires chart images"):
        processor(text=prompt, return_tensors="pt")
    assert packed.input_ids.eq(63).sum(dim=-1).tolist() == [4, 4]
    assert packed.pixel_values.dtype == torch.float32
    logits = wrapper.model(**packed).logits
    assert logits.dtype == torch.bfloat16 and torch.isfinite(logits).all()
    torch.testing.assert_close(
        wrapper.generate(**packed, max_new_tokens=3, use_cache=True),
        wrapper.generate(**packed, max_new_tokens=3, use_cache=False),
    )


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_chart_quantize_save_reload_public_inference(tmp_path, method):
    source = tmp_path / "source"
    _fixture(source)
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=True))
    wrapper = GPTQModel.load(source, quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH, hub=HubConfig(offline=True))
    assert wrapper.awq_fold_declarations(None) == []
    assert wrapper.checkpoint_source.resolve_tensor_source(_VISION_QKV, "weight")[0] == _RELEASED_VISION_QKV
    rows = [_prepare(wrapper.processor, _conversation(_chart(size))) for size in ((31, 19), (19, 31), (18, 19))]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapper.save(output)
    model = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH, hub=HubConfig(offline=True))
    parts = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down")
    names = {f"model.language_model.layers.{index}.{part}" for index in range(2) for part in parts}
    assert {name for name, module in model.model.named_modules() if isinstance(module, BaseQuantLinear)} == names
    assert model.model.get_input_embeddings().weight is model.model.lm_head.weight
    vision_weight = model.model.get_parameter(f"{_VISION_QKV}.weight")
    torch.testing.assert_close(vision_weight, torch.full_like(vision_weight, 0.0625), atol=0, rtol=0)
    sample = _prepare(model.processor, _conversation(_chart()))
    torch.testing.assert_close(sample.input_ids, rows[0].input_ids)
    torch.testing.assert_close(sample.pixel_values, rows[0].pixel_values)
    with torch.inference_mode():
        result = model.generate(**sample, max_new_tokens=3)
    assert result.shape[1] > sample.input_ids.shape[1]
