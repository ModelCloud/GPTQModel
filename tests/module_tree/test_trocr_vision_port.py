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
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.trocr_vision import TrOCRVisionQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeConfig, NativeProcessor
from gptqmodel.models.ports.trocr_vision import TrOCRForConditionalGeneration, TrOCRImageTextConfig
from gptqmodel.models.ports.trocr_vision.checkpoint import checkpoint_key
from gptqmodel.models.ports.trocr_vision.processing import TrOCRProcessor
from tests.tiny_tokenizer import write_tiny_tokenizer


def _vision_options():
    return {"model_type": "vit", "image_size": 24, "patch_size": 4, "hidden_size": 32,
            "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 64, "qkv_bias": False}


def _decoder_options():
    return {"model_type": "trocr", "d_model": 64, "vocab_size": 64, "max_position_embeddings": 48,
            "decoder_layers": 2, "decoder_attention_heads": 4, "decoder_ffn_dim": 96,
            "cross_attention_hidden_size": 32, "is_decoder": True, "add_cross_attention": True,
            "decoder_start_token_id": 2, "pad_token_id": 1, "bos_token_id": 0, "eos_token_id": 2}


def _options():
    return {"model_type": "vision-encoder-decoder", "encoder": _vision_options(), "decoder": _decoder_options(),
            "is_encoder_decoder": True, "tie_word_embeddings": False, "attn_implementation": "eager"}


def _image():
    return torch.arange(3 * 41 * 15).view(3, 15, 41).remainder(251).to(torch.uint8)


def test_released_tensor_inventory_and_decoder_plan():
    config = TrOCRImageTextConfig.from_dict({
        "model_type": "vision-encoder-decoder",
        "encoder": {"model_type": "vit"},
        "decoder": {**_decoder_options(), "d_model": 1024, "vocab_size": 50265, "decoder_layers": 12,
                    "decoder_attention_heads": 16, "decoder_ffn_dim": 4096, "max_position_embeddings": 512,
                    "cross_attention_hidden_size": 768},
    })
    with torch.device("meta"):
        model = TrOCRForConditionalGeneration(config)
    tensors = {name: list(value.shape) for name, value in model.state_dict().items()
               if name != "decoder.output_projection.weight"}
    digest = hashlib.sha256(json.dumps(tensors, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert len(tensors) == 478
    assert digest == "091bca30c4b50a3614405e99a817a494a732208e154309ae0691e417f244475c"
    plan = ModulePlan.from_tree(TrOCRVisionQModel.module_tree)
    layer = model.decoder.model.decoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    for name in owners:
        spec = plan.find(name)
        assert spec is not None, name
        assert spec.quantize or "!" in spec.flags, name
    assert sum(plan.find(name).quantize for name in owners) == 10
    assert TrOCRVisionQModel.awq_fold_declarations(None, layer) == []


@torch.no_grad()
def test_reference_vision_memory_logits_and_cache():
    lib = pytest.importorskip("transformers")
    cfg = lib.VisionEncoderDecoderConfig.from_encoder_decoder_configs(
        lib.ViTConfig(**_vision_options()), lib.TrOCRConfig(**_decoder_options()),
        bos_token_id=0, pad_token_id=1, eos_token_id=2, decoder_start_token_id=2, attn_implementation="eager",
    )
    ref = lib.VisionEncoderDecoderModel(cfg).eval()
    model = TrOCRForConditionalGeneration(TrOCRImageTextConfig.from_dict(_options())).eval()
    reference_keys = {checkpoint_key(key): value for key, value in ref.state_dict().items()
                      if not key.startswith("encoder.pooler.")}
    assert model.load_state_dict(reference_keys, strict=True).missing_keys == []
    images = torch.sin(torch.arange(2 * 3 * 24**2).view(2, 3, 24, 24) / 41.0)
    decoder_ids = torch.tensor([[2, 12, 24], [2, 19, 27]])
    labels = torch.tensor([[12, 24, 2], [19, 27, -100]])
    params = {"pixel_values": images, "decoder_input_ids": decoder_ids, "labels": labels,
              "output_attentions": True, "output_hidden_states": True, "use_cache": False}
    expected, actual = ref(**params), model(**params)
    for name in ("logits", "loss", "encoder_last_hidden_state", "encoder_hidden_states",
                 "encoder_attentions", "decoder_hidden_states", "decoder_attentions", "cross_attentions"):
        torch.testing.assert_close(actual[name], expected[name], atol=2e-6, rtol=1e-4)
    cropped = images[:, :, :16, :20]
    patch_mask = torch.ones(2, 1 + 4 * 5, dtype=torch.long)
    patch_mask[1, -4:] = 0
    vision_options = {"interpolate_pos_encoding": True, "attention_mask": patch_mask, "output_attentions": True}
    encoded = model.encoder(cropped, **vision_options)
    expected_encoding = ref.encoder(cropped, **vision_options)
    torch.testing.assert_close(encoded.last_hidden_state, expected_encoding.last_hidden_state, atol=2e-6, rtol=1e-4)
    torch.testing.assert_close(encoded.attentions, expected_encoding.attentions, atol=2e-6, rtol=1e-4)
    memory = model.encoder(images)
    prefix = model(encoder_outputs=memory, decoder_input_ids=decoder_ids[:, :-1], use_cache=True)
    step = model(encoder_outputs=memory, decoder_input_ids=decoder_ids[:, -1:], cache=prefix.cache, use_cache=True)
    torch.testing.assert_close(step.logits, actual.logits[:, -1:], atol=2e-6, rtol=1e-4)
    options = {"pixel_values": images, "max_new_tokens": 3, "do_sample": False}
    cached = model.generate(**options, use_cache=True)
    assert torch.equal(cached, model.generate(**options, use_cache=False))
    assert torch.equal(cached, ref.generate(**options, use_cache=True))


@torch.no_grad()
def test_unmasked_sdpa_reads_all_image_patches():
    eager_config = TrOCRImageTextConfig.from_dict(_options())
    sdpa_config = TrOCRImageTextConfig.from_dict({**_options(), "attn_implementation": "sdpa"})
    eager = TrOCRForConditionalGeneration(eager_config).eval()
    sdpa = TrOCRForConditionalGeneration(sdpa_config).eval()
    sdpa.load_state_dict(eager.state_dict())
    pixels = torch.sin(torch.arange(3 * 24**2).view(1, 3, 24, 24) / 41.0)
    expected = eager.encoder(pixels).last_hidden_state
    actual = sdpa.encoder(pixels).last_hidden_state
    assert sdpa.encoder.config._attn_implementation == "sdpa"
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-4)


def _save_fixture(destination, size):
    destination.mkdir(exist_ok=True)
    model = TrOCRForConditionalGeneration(TrOCRImageTextConfig.from_dict(_options())).eval()
    model.save(destination)
    (destination / "config.json").write_text(json.dumps(_options()))
    (destination / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "ViTImageProcessor", "size": size,
    }))
    write_tiny_tokenizer(destination, vocab_size=64)
    return model


def test_trocr_nested_processor_asset_selection(tmp_path, monkeypatch):
    from gptqmodel.models.ports.runtime import image_processing_base
    selected = tmp_path / "nested"
    _save_fixture(tmp_path, 20)
    _save_fixture(selected, 24)
    tokenizer_path = selected / "tokenizer.json"
    tokenizer_payload = json.loads(tokenizer_path.read_text())
    vocab = tokenizer_payload["model"]["vocab"]
    vocab["e"], vocab["t"] = vocab["t"], vocab["e"]
    tokenizer_path.write_text(json.dumps(tokenizer_payload))
    calls = []
    resolver = image_processing_base.cached_file

    def record(path, filename, **kwargs):
        if filename == "preprocessor_config.json":
            calls.append((path, kwargs["subfolder"], kwargs["revision"], kwargs["local_files_only"], kwargs["token"]))
        return resolver(path, filename, **kwargs)

    monkeypatch.setattr(image_processing_base, "cached_file", record)
    options = {"auth": "fixture-credential", "revision": "revision-example", "local_files_only": True}
    config = NativeConfig.load(str(tmp_path), subfolder=selected.name, **options)
    assert config.model_type == "trocr_vision"
    assert local_model_loader_for_config(_options()) is TrOCRVisionQModel.loader
    sub = NativeProcessor.load(str(tmp_path), subfolder=selected.name, **options)
    direct = TrOCRProcessor.load(str(selected), **options)
    root = TrOCRProcessor.load(str(tmp_path), **options)
    assert isinstance(sub, TrOCRProcessor)
    torch.testing.assert_close(sub(images=_image(), return_tensors="pt").pixel_values,
                               direct(images=_image(), return_tensors="pt").pixel_values, atol=0, rtol=0)
    assert root(images=_image(), return_tensors="pt").pixel_values.shape[-2:] == (20, 20)
    assert sub(images=_image(), return_tensors="pt").pixel_values.shape[-2:] == (24, 24)
    assert calls[0] == (str(tmp_path), selected.name, "revision-example", True, "fixture-credential")
    assert sub.tokenizer.encode("text") == direct.tokenizer.encode("text") != root.tokenizer.encode("text")
    wrapped = GPTQModel.load(str(tmp_path), hub=HubConfig(subfolder=selected.name, revision=options["revision"], offline=True), auth=options["auth"], placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    assert wrapped.processor.tokenizer.encode("text") == direct.tokenizer.encode("text")
    torch.testing.assert_close(wrapped.processor(images=_image(), return_tensors="pt").pixel_values,
                               direct(images=_image(), return_tensors="pt").pixel_values, atol=0, rtol=0)


@pytest.mark.parametrize("quant_config", [GPTQConfig, AWQConfig])
def test_image_calibration_pack_save_reload(tmp_path, quant_config):
    source = tmp_path / "source"
    _save_fixture(source, 24)
    quant = quant_config(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=True))
    wrapper = GPTQModel.load(str(source), quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), hub=HubConfig(offline=True))
    rows = [wrapper.processor(images=_image(), return_tensors="pt",
                              text=value) for value in ("hello world", "some random words")]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    packed = GPTQModel.load(str(saved), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, hub=HubConfig(offline=True))
    assert sum(hasattr(module, "qweight") for module in packed.model.decoder.modules()) == 20
    assert all(not hasattr(module, "qweight") for module in packed.model.encoder.modules())
    assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    pixels = packed.processor(images=_image(), return_tensors="pt").pixel_values
    generated = packed.generate(pixel_values=pixels, max_new_tokens=3, use_cache=True)
    assert generated.shape[-1] > 1
