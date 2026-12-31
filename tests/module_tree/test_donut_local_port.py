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
from gptqmodel.models.definitions.donut import DonutQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.donut.checkpoint import checkpoint_key
from gptqmodel.models.ports.donut.configuration import DonutConfig, DonutVisionConfig
from gptqmodel.models.ports.donut.modeling import (
    DonutForConditionalGeneration,
    DonutVisionEncoder,
    DonutWindowAttn,
)
from gptqmodel.models.ports.donut.processing import DonutImageProcessor, DonutProcessor
from gptqmodel.models.ports.native.auto import NativeConfig, NativeProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


def _vision_options():
    return {"model_type": "donut-swin", "image_size": [29, 37], "patch_size": 2,
            "embed_dim": 16, "depths": [2, 2], "num_heads": [2, 4], "window_size": 3}


def _text_options():
    return {"model_type": "mbart", "d_model": 48, "vocab_size": 64, "decoder_layers": 2, "decoder_attention_heads": 4,
            "decoder_ffn_dim": 64, "max_position_embeddings": 48, "scale_embedding": True, "is_decoder": True,
            "add_cross_attention": True, "is_encoder_decoder": False}


def _options():
    return {"model_type": "vision-encoder-decoder", "encoder": _vision_options(), "decoder": _text_options(),
            "decoder_start_token_id": 0, "attn_implementation": "eager"}


def _image():
    return torch.arange(3 * 33 * 23).view(3, 33, 23).remainder(217).to(torch.uint8)


@pytest.mark.parametrize(("size", "vocab", "positions", "digest"), [
    ([1280, 960], 57580, 768, "1d944fa103b880774aa03a1ab0abaa1bf7be1b8733281ad500d85098679fd2d2"),
    ([2560, 1920], 57532, 128, "38863f785290d603436ee069e21be3695e5f2d28bd9e30ce0f32177e0d483850"),
])
def test_released_composition_inventory_and_plan(size, vocab, positions, digest):
    payload = {"model_type": "vision-encoder-decoder", "tie_word_embeddings": False,
               "encoder": {"model_type": "donut-swin", "image_size": size},
               "decoder": {"model_type": "mbart", "vocab_size": vocab, "max_position_embeddings": positions,
                           "num_hidden_layers": 12, "decoder_layers": 4, "tie_word_embeddings": True}}
    assert local_model_loader_for_config(payload) is DonutQModel.loader
    config = DonutConfig.from_dict(payload)
    assert config.model_type == "donut" and config.decoder.decoder_layers == 4
    assert config.tie_word_embeddings
    saved = config.to_dict()
    saved["decoder"]["num_hidden_layers"] = 12
    assert DonutConfig.from_dict(saved).decoder.decoder_layers == 4
    with torch.device("meta"):
        model = DonutForConditionalGeneration(config)
    tensors = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(tensors) == 484
    assert hashlib.sha256(json.dumps(tensors, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(DonutQModel.module_tree)
    layer = model.decoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    dense = {"input_layernorm", "cross_attn_layer_norm", "pre_mlp_layernorm"}
    for name in owners:
        spec = plan.find(name)
        assert spec is not None
        assert spec.quantize or ("!" in spec.flags and name in dense)
    assert sum(plan.find(name).quantize for name in owners) == 10
    assert plan.find("self_attn.q.extension") is None
    assert not DonutQModel.awq_fold_declarations(None, layer)


@pytest.mark.parametrize(("encoder", "decoder"), [("donut-swin", "trocr"), ("vit", "mbart")])
def test_other_generic_vision_compositions_are_excluded(encoder, decoder):
    payload = {"model_type": "vision-encoder-decoder", "encoder": {"model_type": encoder}, "decoder": {"model_type": decoder}}
    assert local_model_loader_for_config(payload) is None


@torch.no_grad()
def test_rectangular_document_matches_reference_and_cache():
    lib = pytest.importorskip("transformers")
    config = lib.VisionEncoderDecoderConfig.from_encoder_decoder_configs(
        lib.DonutSwinConfig(**_vision_options()), lib.MBartConfig(**_text_options()), decoder_start_token_id=0,
        pad_token_id=1, eos_token_id=2, attn_implementation="eager",
    )
    with torch.random.fork_rng():
        torch.manual_seed(674)
        ref = lib.VisionEncoderDecoderModel(config).eval()
    for stage in ref.encoder.encoder.layers:
        for layer in stage.blocks:
            table = layer.attention.self.relative_position_bias_table
            table.copy_(torch.sin(torch.arange(table.numel()).view_as(table) / 13))
    native = DonutForConditionalGeneration(DonutConfig.from_dict(_options())).eval()
    native.load_state_dict({checkpoint_key(name): value for name, value in ref.state_dict().items()}, strict=True)
    pixels = torch.sin(torch.arange(2 * 3 * 29 * 37).view(2, 3, 29, 37) / 100)
    ids = torch.tensor([[55, 13, 10], [56, 14, 11]])
    labels = torch.tensor([[13, 10, 2], [14, 11, -100]])
    expected = ref(pixel_values=pixels, decoder_input_ids=ids, labels=labels,
                   use_cache=False, output_attentions=True, output_hidden_states=True)
    actual = native(pixel_values=pixels, decoder_input_ids=ids, labels=labels,
                    use_cache=False, output_attentions=True, output_hidden_states=True)
    for name in ("logits", "loss", "encoder_last_hidden_state", "encoder_hidden_states", "encoder_attentions",
                 "decoder_hidden_states", "decoder_attentions", "cross_attentions"):
        torch.testing.assert_close(actual[name], expected[name], rtol=1e-4, atol=4e-6)
    memory = native.encoder(pixels)
    prefill = native(encoder_outputs=memory, decoder_input_ids=ids[:, :-1], use_cache=True)
    tail = native(encoder_outputs=memory, decoder_input_ids=ids[:, -1:], cache=prefill.cache, use_cache=True)
    torch.testing.assert_close(tail.logits, actual.logits[:, -1:], rtol=1e-4, atol=4e-6)
    generated = native.generate(pixel_values=pixels, decoder_input_ids=ids, max_new_tokens=4, use_cache=True)
    uncached = native.generate(pixel_values=pixels, decoder_input_ids=ids, max_new_tokens=4, use_cache=False)
    assert torch.equal(generated, uncached)
    assert torch.equal(generated[:, :ids.size(1)], ids)


def test_encoder_defaults_to_eager_and_rejects_sdpa():
    config = DonutVisionConfig(
        image_size=16, patch_size=2, embed_dim=16, depths=[1], num_heads=[2], window_size=4,
    )
    encoder = DonutVisionEncoder(config)
    assert encoder.config._attn_implementation == "eager"
    with pytest.raises(ValueError):
        DonutVisionEncoder(DonutVisionConfig(
            image_size=16, patch_size=2, embed_dim=16, depths=[1], num_heads=[2], window_size=4,
            attn_implementation="sdpa",
        ))
    options = _options()
    options.pop("attn_implementation")
    model = DonutForConditionalGeneration(DonutConfig.from_dict(options))
    assert model.config._attn_implementation == "sdpa"
    assert model.encoder.config._attn_implementation == "eager"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_window_attention_matches_reference_scaling_and_softmax(dtype):
    lib = pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.donut.modeling_donut_swin import DonutSwinAttention

    width, heads, window = 16, 2, 4
    config = DonutVisionConfig(
        image_size=16, patch_size=2, embed_dim=width, depths=[1], num_heads=[heads],
        window_size=window, qkv_bias=True, attention_dropout=0.0, attn_implementation="eager",
    )
    torch.manual_seed(7)
    reference = DonutSwinAttention(
        lib.DonutSwinConfig(
            window_size=window, attention_probs_dropout_prob=0.0, qkv_bias=True,
            attn_implementation="eager",
        ),
        width, heads, window,
    ).eval()
    local = DonutWindowAttn(
        config, width, heads, window_size=window, **DonutVisionEncoder._stage_kwargs(None, config, 0)
    ).eval()
    with torch.no_grad():
        for target, source in (("q", "query"), ("k", "key"), ("v", "value")):
            getattr(local, target).weight.copy_(getattr(reference.self, source).weight)
            getattr(local, target).bias.copy_(getattr(reference.self, source).bias)
        local.out.weight.copy_(reference.output.dense.weight)
        local.out.bias.copy_(reference.output.dense.bias)
        local.relative_position_bias.copy_(reference.self.relative_position_bias_table)
        for parameter in local.parameters():
            parameter.mul_(4)
        for target, source in (("q", "query"), ("k", "key"), ("v", "value")):
            getattr(reference.self, source).weight.copy_(getattr(local, target).weight)
            getattr(reference.self, source).bias.copy_(getattr(local, target).bias)
        reference.output.dense.weight.copy_(local.out.weight)
        reference.output.dense.bias.copy_(local.out.bias)
    inputs = torch.randn(2, window * window, width)
    actual, actual_weights = local.to(dtype)(inputs.to(dtype))
    expected = reference.to(dtype)(inputs.to(dtype), output_attentions=True)
    torch.testing.assert_close(actual.float(), expected[0].float(), atol=0, rtol=0)
    torch.testing.assert_close(actual_weights.float(), expected[1].float(), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_default_encoder_half_precision_matches_reference(dtype):
    lib = pytest.importorskip("transformers", minversion="5.26.0")
    config = lib.VisionEncoderDecoderConfig.from_encoder_decoder_configs(
        lib.DonutSwinConfig(**_vision_options()), lib.MBartConfig(**_text_options()),
        decoder_start_token_id=0, pad_token_id=1, eos_token_id=2,
    )
    with torch.random.fork_rng():
        torch.manual_seed(674)
        reference = lib.VisionEncoderDecoderModel(config).eval()
    options = _options()
    options.pop("attn_implementation")
    native = DonutForConditionalGeneration(DonutConfig.from_dict(options)).eval()
    native.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    reference = reference.to(dtype)
    native = native.to(dtype)
    pixels = torch.sin(torch.arange(2 * 3 * 29 * 37).view(2, 3, 29, 37) / 100).to(dtype)
    ids = torch.tensor([[55, 13, 10], [56, 14, 11]])
    with torch.no_grad():
        expected = reference(pixel_values=pixels, decoder_input_ids=ids, use_cache=False)
        actual = native(pixel_values=pixels, decoder_input_ids=ids, use_cache=False)
    torch.testing.assert_close(actual.encoder_last_hidden_state, expected.encoder_last_hidden_state, atol=0, rtol=0)
    torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)


@pytest.mark.parametrize("align", [False, True])
def test_document_preprocessing_retains_legacy_canvas_order(align):
    lib = pytest.importorskip("transformers")
    images = [_image(), _image().transpose(-1, -2)]
    options = {"do_convert_rgb": True, "size": [47, 61], "resample": 2, "do_align_long_axis": align}
    expected = lib.DonutImageProcessor(**options)(images, return_tensors="pt")
    actual = DonutImageProcessor(**options)(images)
    assert actual.pixel_values.shape == (2, 3, 61, 47)
    torch.testing.assert_close(actual.pixel_values, expected.pixel_values, atol=0, rtol=0)


@pytest.fixture(params=["shared-width", "projected-width"])
def checkpoint(tmp_path, request):
    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["structured receipt", "total 14.35"])
    processor = DonutProcessor(DonutImageProcessor(size=[37, 29]), TokenizersBackend.load(tmp_path))
    processor.save(tmp_path)
    options = _options()
    if request.param == "shared-width":
        options["decoder"]["d_model"] = 32
    with torch.random.fork_rng():
        torch.manual_seed(918)
        model = DonutForConditionalGeneration(DonutConfig.from_dict(options)).eval()
    keys = {
        "encoder.stages.0.layers.0.self_attn.relative_position_index":
            "encoder.encoder.layers.0.blocks.0.attention.self.relative_position_index",
        "decoder.layers.0.cross_attn.q.weight": "decoder.model.decoder.layers.0.encoder_attn.q_proj.weight",
        "decoder.token_embedding.weight": "decoder.model.decoder.embed_tokens.weight",
        "lm_head.weight": "decoder.lm_head.weight",
        "encoder_projection.weight": "enc_to_dec_proj.weight",
        "encoder_projection.bias": "enc_to_dec_proj.bias",
    }
    values = model.state_dict()
    state = {keys.get(name, name): value for name, value in values.items()}
    model.save(tmp_path, state_dict=state)
    options["decoder"]["num_hidden_layers"] = 12
    options["auto_map"] = {"AutoConfig": "forbidden.Loader"}
    (tmp_path / "config.json").write_text(json.dumps(options))
    return model


@pytest.mark.parametrize("method", (GPTQConfig, AWQConfig))
def test_document_packed_round_trip_and_native_processor(tmp_path, checkpoint, method):
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    quant.fallback = None
    assert type(NativeConfig.load(tmp_path)) is DonutConfig
    wrapped = GPTQModel.load(tmp_path, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH, hub=HubConfig(offline=True))
    assert isinstance(wrapped, DonutQModel)
    assert wrapped.model._model_init_kwargs["local_files_only"] is True
    patch = wrapped.processor(images=_image())
    decoder_ids = torch.tensor([[55, 13, 7, 11]])
    row = dict(patch, decoder_input_ids=decoder_ids)
    wrapped.quantize(CalibrationConfig(dataset=[row], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapped.save(output)
    loaded = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH, hub=HubConfig(offline=True))
    assert sum(hasattr(module, "qweight") for module in loaded.model.decoder.modules()) == 20
    assert loaded.model.lm_head.weight is loaded.model.decoder.token_embedding.weight
    for name, value in loaded.model.encoder.state_dict().items():
        torch.testing.assert_close(value, checkpoint.encoder.state_dict()[name].to(value), atol=0, rtol=0)
    with torch.no_grad():
        assert torch.isfinite(loaded.model(**row).logits).all()
        generated = loaded.generate(**row, max_new_tokens=3, use_cache=True)
    assert torch.equal(generated[:, :decoder_ids.size(1)], decoder_ids)
    processor = NativeProcessor.load(output, local_files_only=True)
    torch.testing.assert_close(processor(images=_image()).pixel_values, patch.pixel_values)
    assert processor.token2json("<s_cord><s_total><s_price>14.35</s_price></s_total>") == {"total": {"price": "14.35"}}
    assert processor.token2json("<s_item>A</s_item><sep/><s_item>B</s_item>") == [{"item": "A"}, {"item": "B"}]
