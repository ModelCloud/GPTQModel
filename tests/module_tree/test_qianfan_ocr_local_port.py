# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path
from shutil import copytree

import pytest
import torch
from PIL import Image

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
from gptqmodel.models.definitions.qianfan_ocr import QianfanOCRQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeConfig, NativeForImageTextToText, NativeProcessor
from gptqmodel.models.ports.native.got_ocr2.image_processing_got_ocr2 import GotOcr2ImageProcessor
from gptqmodel.models.ports.qianfan_ocr.checkpoint import checkpoint_key
from gptqmodel.models.ports.qianfan_ocr.configuration import QianfanOCRConfig, QianfanOCRVisionConfig
from gptqmodel.models.ports.qianfan_ocr.modeling import QianfanOCRForConditionalGeneration
from gptqmodel.models.ports.qianfan_ocr.processing import QianfanOCRProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.reshard import SaveConfig, ShardConfig
from gptqmodel_torch.defusing import get_checkpoint_conversion_mapping
from tests.tiny_tokenizer import write_tiny_tokenizer


DENSE = {"input_layernorm", "post_attn_layernorm", "self_attn.q_norm", "self_attn.k_norm"}
PACKED = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
TEMPLATE = (
    "{% for message in messages %}{% for content in message.content %}"
    "{% if content.type == 'image' %}<image>{% else %}{{ content.text }}{% endif %}"
    "{% endfor %}{% endfor %}{% if add_generation_prompt %} Answer:{% endif %}"
)


def test_qianfan_ocr_released_tensor_inventory_and_plan():
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "ports" / "qianfan_ocr"
    config = NativeConfig.load(fixture)
    with torch.device("meta"):
        model = QianfanOCRForConditionalGeneration(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == 745
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "72a394f0326760fce50df581d390d8683b89192dfabcf8c0f56834e7143fc08d"
    plan = ModulePlan.from_tree(QianfanOCRQModel.module_tree)
    layers = model.model.language_model.layers
    assert len(layers) == 36
    for layer in layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert owners == DENSE | PACKED
        assert {owner for owner in owners if plan.find(owner).quantize} == PACKED
        assert QianfanOCRQModel.awq_fold_declarations(None, layer) == []


@pytest.fixture
def checkpoint(tmp_path):
    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["Read the document.", "Answer:"])
    tokenizer = TokenizersBackend.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<img>", "</img>", "<IMG_CONTEXT>"]})
    processor = QianfanOCRProcessor(
        GotOcr2ImageProcessor(
            size={"height": 32, "width": 32}, min_patches=1, max_patches=4, crop_to_patches=False,
        ),
        tokenizer, image_seq_length=16, chat_template=TEMPLATE,
    )
    processor.save(tmp_path)
    config = QianfanOCRConfig(
        image_token_id=processor.image_token_id,
        image_seq_length=16,
        vision_config={
            "hidden_size": 24, "intermediate_size": 48, "num_hidden_layers": 2, "num_attention_heads": 4,
            "image_size": 32, "patch_size": 4,
        },
        text_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 8, "vocab_size": len(tokenizer), "max_position_embeddings": 256,
            "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id,
        },
    )
    with torch.random.fork_rng():
        torch.manual_seed(904)
        model = QianfanOCRForConditionalGeneration(config).eval()

    # Exercise each publisher prefix and the single stored Q/K/V matrix.
    weights = dict(model.state_dict())
    released_keys = (
        "vision_model.embeddings.class_embedding",
        "vision_model.embeddings.position_embedding",
        "vision_model.embeddings.patch_embedding.weight",
        "vision_model.encoder.layers.0.attn.qkv.weight",
        "vision_model.encoder.layers.0.attn.qkv.bias",
        "vision_model.encoder.layers.0.attn.proj.weight",
        "vision_model.encoder.layers.1.ls1",
        "vision_model.encoder.layers.1.norm2.weight",
        "vision_model.encoder.layers.1.mlp.fc1.weight",
        "language_model.model.embed_tokens.weight",
        "language_model.model.layers.1.self_attn.q_proj.weight",
        "language_model.model.layers.0.mlp.up_proj.weight",
        "language_model.lm_head.weight",
        "mlp1.0.weight",
        "mlp1.1.weight",
        "mlp1.3.weight",
    )
    for source in released_keys:
        weights[source] = weights.pop(checkpoint_key(source))
    model.save(tmp_path, state_dict=weights, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="24KB")))

    config_path = tmp_path / "config.json"
    fields = json.loads(config_path.read_text())
    fields["select_layer"] = fields.pop("vision_feature_layer")
    fields["vision_config"]["qkv_bias"] = fields["vision_config"].pop("attention_bias")
    config_path.write_text(json.dumps(fields))
    return model


def chat(processor, image):
    return processor.apply_chat_template(
        [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": "Read the document."},
        ]}],
        add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    )


@torch.no_grad()
def test_qianfan_ocr_released_checkpoint_plan_and_batched_processor(tmp_path, checkpoint):
    config = NativeConfig.load(tmp_path)
    assert isinstance(config, QianfanOCRConfig)
    assert isinstance(config.vision_config, QianfanOCRVisionConfig)
    assert config.vision_config.attention_bias and config.vision_feature_layer == -1
    assert get_checkpoint_conversion_mapping("qianfan_ocr")

    model, loading_info = NativeForImageTextToText.load(tmp_path, output_loading_info=True)
    assert not loading_info["missing_keys"]
    assert not loading_info["unexpected_keys"]
    assert not loading_info["mismatched_keys"]
    assert model.lm_head.weight.data_ptr() != model.get_input_embeddings().weight.data_ptr()
    assert model.model.vision_tower.encoder.layer[0].self_attn.fused_qkv.weight.shape == (72, 24)
    plan = ModulePlan.from_tree(QianfanOCRQModel.module_tree)
    owners = {name.rsplit(".", 1)[0] for name in model.model.language_model.layers[0].state_dict()}
    assert owners == DENSE | PACKED
    assert all(plan.find(name).quantize for name in PACKED)
    assert all(not plan.find(name).quantize for name in DENSE)

    square, wide = Image.new("RGB", (32, 32), "red"), Image.new("RGB", (96, 32), "blue")
    processor = NativeProcessor.load(tmp_path)
    prompt = "<image> Read the document."
    inputs = processor(images=[[square], [wide, square]], text=[prompt, prompt + " <image>"], padding=True, return_tensors="pt")
    assert inputs.pixel_values.shape == (6, 3, 32, 32)
    assert inputs.input_ids.eq(config.image_token_id).sum(dim=1).tolist() == [16, 80]
    assert inputs.attention_mask[0, 0].item() == 0
    assert inputs.attention_mask[1, 0].item() == 1
    assert processor(images=wide, text=prompt, crop_to_patches=False, return_tensors="pt").pixel_values.shape[0] == 1
    assert chat(processor, square).input_ids.eq(config.image_token_id).sum().item() == 16
    with pytest.raises(ValueError, match="number of images"):
        processor(images=wide, text="Read the document.")
    with pytest.raises(ValueError, match="no images"):
        processor(text=prompt)

    dense = checkpoint(**inputs, use_cache=False).logits
    torch.testing.assert_close(model(**inputs, use_cache=False).logits, dense)
    wrapper = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    assert isinstance(wrapper, QianfanOCRQModel)
    torch.testing.assert_close(wrapper.model(**inputs, use_cache=False).logits, dense)
    first_layer = model.get_image_features(inputs.pixel_values, vision_feature_layer=0).pooler_output
    last_layer = model.get_image_features(inputs.pixel_values).pooler_output
    assert first_layer.shape == last_layer.shape == (6, 16, 32)
    assert not torch.equal(first_layer, last_layer)
    greedy = model.generate(**inputs, max_new_tokens=3, do_sample=False, use_cache=True)
    torch.testing.assert_close(greedy, model.generate(**inputs, max_new_tokens=3, do_sample=False, use_cache=False))


@torch.no_grad()
def test_qianfan_ocr_loads_selected_processor_assets(tmp_path, checkpoint):
    subfolder = "published/variant"
    selected = tmp_path / subfolder
    copytree(tmp_path, selected, ignore=lambda _path, _names: ["published"])
    root_template = tmp_path / "chat_template.jinja"
    root_template.write_text("wrong template")

    opts = {'placement': PlacementConfig(device='cpu'), 'dtypes': DtypeConfig(compute=torch.float32)}
    direct = GPTQModel.load(selected, hub=HubConfig(offline=True), **opts)
    nested = GPTQModel.load(tmp_path, hub=HubConfig(offline=True, subfolder=subfolder), **opts)
    square = Image.new("RGB", (32, 32), "green")
    direct_inputs = chat(direct.processor, square)
    nested_inputs = chat(nested.processor, square)
    assert nested_inputs.input_ids.eq(nested.model.config.image_token_id).sum().item() == 16
    torch.testing.assert_close(dict(direct_inputs), dict(nested_inputs), rtol=0, atol=0)
    torch.testing.assert_close(
        direct(**direct_inputs, use_cache=False).logits, nested(**nested_inputs, use_cache=False).logits,
        rtol=0, atol=0,
    )


@pytest.mark.parametrize("algorithm", [GPTQConfig, AWQConfig])
def test_qianfan_ocr_pack_reload_with_processor(tmp_path, checkpoint, algorithm):
    index_path = tmp_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    names = index["weight_map"]
    key = "language_model.model.layers.1.self_attn.q_proj.weight"
    shard = names[key]
    assert list(names.values()).count(shard) > 1
    names[key] = next(other for other in names.values() if other != shard)
    stale_index = json.dumps(index)
    index_path.write_text(stale_index)

    quant = algorithm(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=algorithm is GPTQConfig), fallback=None)
    wrapper = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    if algorithm is GPTQConfig:
        assert wrapper.checkpoint_source.session.shard_of(key) == shard
    page = Image.new("RGB", (32, 32), "red")
    sample = chat(wrapper.processor, page)
    calibration = CalibrationConfig(dataset=[sample], batch_size=1, min_length=1)
    wrapper.quantize(calibration, backend=BACKEND.TORCH)
    expected = {f"model.language_model.layers.{index}.{name}" for index in range(2) for name in PACKED}
    assert {name for name, mod in wrapper.model.named_modules() if isinstance(mod, BaseQuantLinear)} == expected

    output = tmp_path / "packed"
    wrapper.save(output)
    restored = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert {name for name, mod in restored.model.named_modules() if isinstance(mod, BaseQuantLinear)} == expected
    reparsed = chat(restored.processor, page)
    for key in sample:
        torch.testing.assert_close(reparsed[key], sample[key], atol=0, rtol=0)
    with torch.inference_mode():
        original = wrapper.model(**sample, use_cache=False).logits
        torch.testing.assert_close(restored.model(**reparsed, use_cache=False).logits, original, atol=0, rtol=0)
    assert torch.isfinite(original).all()
    assert index_path.read_text() == stale_index


@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [
        (torch.float32, 1e-5, 1e-5),
        (torch.float16, 5e-4, 5e-4),
        (torch.bfloat16, 2e-3, 2e-3),
    ],
)
def test_qianfan_ocr_vision_attention_qk_norm_matches_reference(dtype, atol, rtol):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.qianfan_ocr.modeling_qianfan_ocr import (
        QianfanOCRVisionAttention as ReferenceAttention,
    )

    from gptqmodel.models.ports.qianfan_ocr.modeling import QianfanOCRVisionAttn as LocalAttn

    options = {
        "hidden_size": 32,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "hidden_act": "gelu",
        "attention_bias": True,
        "attention_dropout": 0.0,
        "projection_dropout": 0.0,
        "use_qk_norm": True,
    }
    torch.manual_seed(21)
    reference = ReferenceAttention(transformers.QianfanOCRVisionConfig(**options)).to(dtype).eval()
    torch.manual_seed(21)
    local = LocalAttn(QianfanOCRVisionConfig(**options)).to(dtype).eval()
    with torch.no_grad():
        local.fused_qkv.weight.copy_(
            torch.cat((reference.q_proj.weight, reference.k_proj.weight, reference.v_proj.weight))
        )
        local.fused_qkv.bias.copy_(
            torch.cat((reference.q_proj.bias, reference.k_proj.bias, reference.v_proj.bias))
        )
        local.out.weight.copy_(reference.projection_layer.weight)
        local.out.bias.copy_(reference.projection_layer.bias)
        q_weight = torch.linspace(0.5, 2.0, 32)
        k_weight = torch.linspace(2.0, 0.5, 32)
        reference.q_norm.weight.copy_(q_weight)
        reference.k_norm.weight.copy_(k_weight)
        local.q_norm.weight.copy_(q_weight)
        local.k_norm.weight.copy_(k_weight)

    x = torch.randn(2, 7, 32, dtype=dtype)
    with torch.inference_mode():
        expected, _ = reference(x)
        actual, _ = local(x)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    assert checkpoint_key("vision_model.encoder.layers.0.attn.q_norm.weight") == (
        "model.vision_tower.encoder.layer.0.self_attn.q_norm.weight"
    )
    assert checkpoint_key("vision_model.encoder.layers.0.attn.k_norm.weight") == (
        "model.vision_tower.encoder.layer.0.self_attn.k_norm.weight"
    )


def test_qianfan_ocr_vision_attention_projection_dropout_matches_reference():
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.qianfan_ocr.modeling_qianfan_ocr import (
        QianfanOCRVisionAttention as ReferenceAttention,
    )

    from gptqmodel.models.ports.qianfan_ocr.modeling import QianfanOCRVisionAttn as LocalAttn

    options = {
        "hidden_size": 32,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "hidden_act": "gelu",
        "attention_bias": True,
        "attention_dropout": 0.0,
        "projection_dropout": 0.5,
        "use_qk_norm": False,
    }
    torch.manual_seed(21)
    reference = ReferenceAttention(transformers.QianfanOCRVisionConfig(**options)).train()
    torch.manual_seed(21)
    local = LocalAttn(QianfanOCRVisionConfig(**options)).train()
    with torch.no_grad():
        local.fused_qkv.weight.copy_(
            torch.cat((reference.q_proj.weight, reference.k_proj.weight, reference.v_proj.weight))
        )
        local.fused_qkv.bias.copy_(
            torch.cat((reference.q_proj.bias, reference.k_proj.bias, reference.v_proj.bias))
        )
        local.out.weight.copy_(reference.projection_layer.weight)
        local.out.bias.copy_(reference.projection_layer.bias)

    x = torch.randn(2, 7, 32)
    torch.manual_seed(123)
    expected, _ = reference(x)
    torch.manual_seed(123)
    actual, _ = local(x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
