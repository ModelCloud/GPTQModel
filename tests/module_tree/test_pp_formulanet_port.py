# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch
from PIL import Image, ImageDraw
from safetensors import safe_open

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
from gptqmodel.models.definitions.pp_formulanet import PPFormulaNetQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeProcessor
from gptqmodel.models.ports.pp_formulanet.checkpoint import checkpoint_key
from gptqmodel.models.ports.pp_formulanet.configuration import PPFormulaNetConfig
from gptqmodel.models.ports.pp_formulanet.modeling import PPFormulaNetForConditionalGeneration
from gptqmodel.models.ports.pp_formulanet.processing import PPFormulaNetImageProcessor, PPFormulaNetProcessor
from gptqmodel.models.ports.runtime import BaseModelOutputWithPooling
from tests.tiny_tokenizer import write_tiny_tokenizer


def _options():
    return {
        "vision_config": {
            "image_size": 24, "patch_size": 4, "hidden_size": 32, "mlp_dim": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "window_size": 4, "global_attn_indexes": [1],
            "output_channels": 8, "post_conv_in_channels": 8, "post_conv_mid_channels": 16,
            "post_conv_out_channels": 32, "decoder_hidden_size": 32,
        },
        "text_config": {
            "vocab_size": 64, "d_model": 32, "decoder_ffn_dim": 64, "decoder_layers": 2, "decoder_attention_heads": 4,
            "max_position_embeddings": 48, "dropout": 0.0,
        },
    }


def _image(size=(27, 15)):
    image = Image.new("RGB", size, "white")
    painter = ImageDraw.Draw(image)
    painter.line((2, 3, 12, 8), fill=(32, 63, 99), width=2)
    painter.rectangle((7, 5, 11, 9), fill="black")
    return image


@pytest.mark.parametrize(("position_count", "digest"), [
    (1024, "d51dfe90d6d52bffd5397ab9692c6e7dbbfe535e05aedcd729be92d814b69586"),
    (2560, "668a6e9956951b3c6a3bcbea1746c17b4e7570bf6ee061c572258a197704431e"),
])
def test_released_pp_formulanet_shapes_and_decoder_plan(position_count, digest):
    config = PPFormulaNetConfig(vision_config={"image_size": 768}, text_config={"max_position_embeddings": position_count})
    with torch.device("meta"):
        model = PPFormulaNetForConditionalGeneration(config)
    tensors = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert len(tensors) == 398
    assert tensors["model.decoder.position_embedding.weight"] == [position_count + 2, 512]
    assert hashlib.sha256(json.dumps(tensors, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(PPFormulaNetQModel.module_tree)
    owners = {name.rpartition(".")[0] for name in model.get_decoder().layers[0].state_dict()}
    specs = [plan.find(owner) for owner in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 10
    assert model.get_input_embeddings().weight is not model.lm_head.weight


@torch.inference_mode()
def test_native_pp_formulanet_matches_reference_for_processing_vision_logits_and_generation():
    transformers = pytest.importorskip("transformers")
    with torch.random.fork_rng():
        torch.manual_seed(52)
        reference = transformers.PPFormulaNetForConditionalGeneration(
            transformers.PPFormulaNetConfig(**_options(), attn_implementation="eager"),
        ).eval()
        native = PPFormulaNetForConditionalGeneration(PPFormulaNetConfig(**_options(), attn_implementation="eager")).eval()
    source = reference.state_dict()
    translated = {checkpoint_key(key): value for key, value in source.items()}
    assert len(translated) == len(source)
    assert translated.keys() == native.state_dict().keys()
    native.load_state_dict(translated, strict=True)
    torch.testing.assert_close(native.get_decoder().layers[0].cross_attn.k.weight,
                               reference.model.decoder.layers[0].encoder_attn.k_proj.weight, atol=0, rtol=0)
    torch.testing.assert_close(native.get_decoder().layers[0].cross_attn.v.weight,
                               reference.model.decoder.layers[0].encoder_attn.v_proj.weight, atol=0, rtol=0)
    images = [_image(), _image((16, 24))]
    size = {"height": 24, "width": 24}
    pixels = PPFormulaNetImageProcessor(size=size)(images).pixel_values
    expected_pixels = transformers.PPFormulaNetImageProcessor(size=size)(images, return_tensors="pt").pixel_values
    torch.testing.assert_close(pixels, expected_pixels, atol=0, rtol=0)
    memory = native.get_encoder()(pixels)
    expected_memory = reference.get_encoder()(pixels)
    torch.testing.assert_close(memory.pooler_output, expected_memory.pooler_output)
    torch.testing.assert_close(memory.last_hidden_state, expected_memory.last_hidden_state)
    ids = torch.tensor([[2, 5, 7], [2, 3, 1]])
    mask = ids.ne(1).long()
    logits = native(encoder_outputs=memory, decoder_input_ids=ids, decoder_attention_mask=mask, use_cache=False).logits
    expected = reference(encoder_outputs=expected_memory, decoder_input_ids=ids, decoder_attention_mask=mask, use_cache=False)
    torch.testing.assert_close(logits, expected.logits)
    prefill = native(encoder_outputs=memory, decoder_input_ids=ids[:, :2], use_cache=True)
    continuation = native(encoder_outputs=memory, decoder_input_ids=ids[:, 2:], decoder_attention_mask=mask, cache=prefill.cache)
    torch.testing.assert_close(continuation.logits, logits[:, 2:])
    assert continuation.cache.get_seq_length() == 3
    assert continuation.cache.cross_attention_cache.get_seq_length() == memory.pooler_output.size(1)
    options = {"decoder_start_token_id": 2, "forced_eos_token_id": 2, "max_new_tokens": 5}
    generated = native.generate(pixel_values=pixels, use_cache=True, **options)
    torch.testing.assert_close(generated, native.generate(pixel_values=pixels, use_cache=False, **options))
    torch.testing.assert_close(generated, reference.generate(pixel_values=pixels, use_cache=True, **options))


@torch.inference_mode()
def test_static_cross_attention_cache_uses_projected_patch_count():
    config = PPFormulaNetConfig(**_options(), attn_implementation="eager")
    with torch.random.fork_rng():
        torch.manual_seed(11)
        model = PPFormulaNetForConditionalGeneration(config).eval()
        states = BaseModelOutputWithPooling(last_hidden_state=torch.rand(1, 8, 6, 6), pooler_output=torch.rand(1, 4, 32))
    options = {"max_new_tokens": 4, "disable_compile": True, "return_dict_in_generate": True, "output_logits": True}
    dynamic = model.generate(encoder_outputs=states, cache_implementation="dynamic", **options)
    static = model.generate(encoder_outputs=states, cache_implementation="static", **options)
    assert static.cache.cross_attention_cache.layers[0].keys.shape[-2] == 4
    torch.testing.assert_close(static.sequences, dynamic.sequences)
    torch.testing.assert_close(torch.stack(static.logits), torch.stack(dynamic.logits), atol=2e-6, rtol=2e-6)


_RELEASED_SENTINELS = {
    "model.encoder.patch_embedding.proj.weight": "model.encoder.patch_embed.projection.weight",
    "model.encoder.position_embedding": "model.encoder.pos_embed",
    "model.encoder.layers.0.self_attn.fused_qkv.weight": "model.encoder.layers.0.attn.qkv.weight",
    "model.encoder.layers.0.self_attn.rel_pos_h": "model.encoder.layers.0.attn.rel_pos_h",
    "model.decoder.layers.0.cross_attn.k.weight": "model.decoder.layers.0.encoder_attn.k_proj.weight",
    "model.decoder.layers.0.cross_attn.v.weight": "model.decoder.layers.0.encoder_attn.v_proj.weight",
}


def _fixture(destination, width=24):
    model = PPFormulaNetForConditionalGeneration(PPFormulaNetConfig(**_options())).eval()
    weights = {_RELEASED_SENTINELS.get(name, name): value for name, value in model.state_dict().items()}
    model.save(destination, state_dict=weights)
    (destination / "processor_config.json").write_text(json.dumps({
        "image_processor": {
            "image_processor_type": "PPFormulaNetImageProcessor", "size": {"height": 24, "width": width},
        },
        "processor_class": "PPFormulaNetProcessor",
    }))
    write_tiny_tokenizer(destination, vocab_size=64)
    return model


def test_missing_relative_position_table_keeps_its_checkpoint_sibling(tmp_path):
    config = PPFormulaNetConfig(**_options())
    model = PPFormulaNetForConditionalGeneration(config)
    weights = model.state_dict()
    slot = "model.encoder.layers.0.self_attn"
    weights.pop(f"{slot}.rel_pos_h")
    saved_vertical = weights[f"{slot}.rel_pos_w"].fill_(0.125)
    model.save(tmp_path, state_dict=weights)
    loaded = PPFormulaNetForConditionalGeneration.load(tmp_path, dtype=torch.float32)
    attn = loaded.model.encoder.layers[0].self_attn
    torch.testing.assert_close(attn.rel_pos_h, torch.zeros_like(attn.rel_pos_h), atol=0, rtol=0)
    torch.testing.assert_close(attn.rel_pos_w, saved_vertical, atol=0, rtol=0)


def test_nested_formula_processor_loads_its_assets(tmp_path, monkeypatch):
    from gptqmodel.models.ports.runtime import image_processing_base

    _fixture(tmp_path, width=20)
    folder = "variants/formulas"
    selected = tmp_path / folder
    _fixture(selected)
    tokenizer_path = selected / "tokenizer.json"
    payload = json.loads(tokenizer_path.read_text())
    vocab = payload["model"]["vocab"]
    vocab["e"], vocab["t"] = vocab["t"], vocab["e"]
    tokenizer_path.write_text(json.dumps(payload))
    calls = []
    resolver = image_processing_base.cached_file

    def record(path, filename, **kwargs):
        if filename == "processor_config.json":
            calls.append((path, kwargs["subfolder"], kwargs["revision"], kwargs["local_files_only"], kwargs["token"]))
        return resolver(path, filename, **kwargs)

    monkeypatch.setattr(image_processing_base, "cached_file", record)
    options = {"revision": "fixture-variant", "auth": "fixture-token", "local_files_only": True}
    nested = NativeProcessor.load(tmp_path, subfolder=folder, **options)
    direct = PPFormulaNetProcessor.load(selected, **options)
    root = PPFormulaNetProcessor.load(tmp_path, **options)
    assert isinstance(nested, PPFormulaNetProcessor)
    assert nested.tokenizer.encode("text") == direct.tokenizer.encode("text") != root.tokenizer.encode("text")
    assert root(_image()).pixel_values.shape[-2:] == (24, 20)
    assert nested(_image()).pixel_values.shape[-2:] == (24, 24)
    assert calls[0] == (str(tmp_path), folder, "fixture-variant", True, "fixture-token")
    wrapped = GPTQModel.load(tmp_path, hub=HubConfig(subfolder=folder, revision=options["revision"], offline=True), auth=options["auth"], placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    assert wrapped.processor.tokenizer.encode("text") == direct.tokenizer.encode("text")
    torch.testing.assert_close(wrapped.processor(_image()).pixel_values, direct(_image()).pixel_values, atol=0, rtol=0)
    (selected / "processor_config.json").unlink()
    direct.image_processor.save(selected)
    fallback = NativeProcessor.load(tmp_path, subfolder=folder, **options)
    torch.testing.assert_close(fallback(_image()).pixel_values, direct(_image()).pixel_values, atol=0, rtol=0)


@pytest.mark.parametrize("quant_config", [GPTQConfig, AWQConfig])
def test_formula_gptq_and_awq_pack_save_reload(tmp_path, quant_config):
    source = tmp_path / "source"
    model = _fixture(source)
    config = quant_config(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=True))
    wrapper = GPTQModel.load(source, quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), hub=HubConfig(offline=True))
    rows = []
    for expression in ("a + b = c", "n = 3", "x = 0"):
        row = wrapper.processor(_image())
        row["labels"] = wrapper.processor.tokenizer(expression, return_tensors="pt").input_ids
        rows.append(row)
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    baseline = wrapper.generate(**wrapper.processor(_image()), max_new_tokens=3, use_cache=True)
    destination = tmp_path / "packed"
    wrapper.save(destination)
    with safe_open(destination / "model.safetensors", framework="pt") as checkpoint:
        expected = {f"model.decoder.layers.{i}.{leaf}.qweight" for i in range(2) for leaf in (
            "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "cross_attn.q", "cross_attn.k", "cross_attn.v",
            "cross_attn.out", "mlp.up", "mlp.down",
        )}
        assert {key for key in checkpoint.keys() if key.endswith(".qweight")} == expected
        assert "model.encoder.patch_embedding.proj.weight" in checkpoint.keys()
    loaded = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, hub=HubConfig(offline=True))
    assert loaded.model.get_input_embeddings().weight is not loaded.model.lm_head.weight
    for name in _RELEASED_SENTINELS:
        if name.startswith("model.encoder."):
            torch.testing.assert_close(loaded.model.state_dict()[name], model.state_dict()[name].to(torch.bfloat16))
    generated = loaded.generate(**loaded.processor(_image()), max_new_tokens=3, use_cache=True)
    assert generated.shape[-1] > 1
    torch.testing.assert_close(generated, baseline, atol=0, rtol=0)
