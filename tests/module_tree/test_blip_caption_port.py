# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""BLIP caption checkpoint ownership, processor parity, and quantized reload."""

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
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.blip import BlipQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.blip.checkpoint import checkpoint_key
from gptqmodel.models.ports.blip.configuration import BlipConfig
from gptqmodel.models.ports.blip.modeling import (
    BlipForConditionalGeneration,
    BlipForImageTextRetrieval,
    BlipForQuestionAnswering,
    BlipModel,
)
from gptqmodel.models.ports.blip.processing import BlipImageProcessor
from gptqmodel.models.ports.runtime import EncoderDecoderCache


def tiny_config(**kwargs):
    return {
        "architectures": ["BlipForConditionalGeneration"],
        "text_config": {
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "encoder_hidden_size": 48,
            "num_hidden_layers": 2, "num_attention_heads": 4, "max_position_embeddings": 32,
            "bos_token_id": 5, "eos_token_id": 6, "sep_token_id": 3, "pad_token_id": 0,
        },
        "vision_config": {
            "hidden_size": 48, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "image_size": 16, "patch_size": 8,
        },
        **kwargs,
    }


@pytest.mark.parametrize(("vision", "count", "digest"), [
    ({}, 472, "a5c91677d7405a68c5508ddb65832f8f5fc784978c9fefbec325b1435e98a157"),
    ({"hidden_size": 1024, "intermediate_size": 4096, "num_hidden_layers": 24, "num_attention_heads": 16},
     616, "e3d7bebe03a32a5cdc7822cc7424c069dd19775f4b524324eaff67f9710f42f2"),
])
def test_released_keys_and_plan(vision, count, digest):
    config = BlipConfig(vision_config=vision, text_config={"encoder_hidden_size": vision.get("hidden_size", 768)})
    with torch.device("meta"):
        model = BlipForConditionalGeneration(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == count
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(BlipQModel.module_tree)
    block = model.text_decoder.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in block.state_dict()}
    specs = [plan.find(name) for name in owners]
    assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
    assert sum(spec.quantize for spec in specs) == 10
    assert plan.find("cross_attn.self.k_extra") is None
    assert block.cross_attn.self.q.in_features == config.text_config.hidden_size
    assert block.cross_attn.self.k.in_features == config.vision_config.hidden_size
    assert BlipQModel.awq_fold_declarations(None, block) == ()
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight


@torch.no_grad()
def test_caption_forward_matches_reference_with_padded_text_and_rectangular_vision():
    transformers = pytest.importorskip("transformers")
    options = tiny_config(attn_implementation="eager")
    reference = transformers.BlipForConditionalGeneration(transformers.BlipConfig(**options)).eval()
    model = BlipForConditionalGeneration(BlipConfig(**options)).eval()
    supported = model.state_dict()
    translated = {checkpoint_key(name): value for name, value in reference.state_dict().items()
                  if checkpoint_key(name) in supported}
    model.load_state_dict(translated, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 3 * 16 * 24).reshape(2, 3, 16, 24)
    input_ids = torch.tensor([[2, 7, 8, 9, 3], [2, 10, 3, 0, 0]])
    mask = input_ids.ne(0)
    inputs = {
        "pixel_values": pixels, "input_ids": input_ids, "attention_mask": mask,
        "labels": input_ids.masked_fill(~mask, -100), "interpolate_pos_encoding": True,
        "output_attentions": True, "output_hidden_states": True,
    }
    expected = reference(**inputs)
    actual = model(**inputs)
    for name in ("logits", "loss", "image_embeds", "attentions", "hidden_states"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name))
    generation = {"max_new_tokens": 4, "num_beams": 2, "min_new_tokens": 4, "interpolate_pos_encoding": True}
    padded = model.generate(pixels, input_ids=input_ids, attention_mask=mask, **generation)
    uncached = model.generate(pixels, input_ids=input_ids, attention_mask=mask, use_cache=False, **generation)
    torch.testing.assert_close(padded, uncached, rtol=0, atol=0)
    assert torch.equal(input_ids[:, 0], torch.tensor([2, 2]))
    for index, count in enumerate((5, 3)):
        expected_ids = reference.generate(
            pixels[index:index + 1], input_ids=input_ids[index:index + 1, :count].clone(), **generation,
        )
        torch.testing.assert_close(padded[index, -expected_ids.shape[-1]:], expected_ids[0], rtol=0, atol=0)


@torch.no_grad()
def test_text_cache_reuses_image_keys_and_matches_full_caption():
    model = BlipForConditionalGeneration(BlipConfig(**tiny_config())).eval()
    decoder = model.text_decoder
    tokens = torch.tensor([[5, 11, 12, 13]])
    pixels = torch.linspace(-1, 1, 3 * 16 * 16).reshape(1, 3, 16, 16)
    features = model.vision_model(pixels).last_hidden_state
    prefix = decoder(tokens[:, :3], encoder_hidden_states=features, use_cache=True)
    cache = prefix.cache
    assert isinstance(cache, EncoderDecoderCache)
    assert cache.get_seq_length() == 3
    cross_keys = cache.cross_attention_cache.layers[0].keys
    assert cross_keys.shape[-2] == features.shape[1]
    step = decoder(tokens[:, 3:], encoder_hidden_states=features, cache=cache)
    assert step.cache is cache and cache.get_seq_length() == 4
    assert cache.cross_attention_cache.layers[0].keys is cross_keys
    full = decoder(tokens, encoder_hidden_states=features, use_cache=False)
    torch.testing.assert_close(step.logits[:, 0], full.logits[:, -1])


@pytest.fixture
def checkpoint(tmp_path):
    source = tmp_path / "original"
    source.mkdir()
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[DEC]", "unused",
                  "two", "birds", "stand", "on", "a", "rock", "this", "picture", "."]
    (source / "vocab.txt").write_text("\n".join(vocabulary) + "\n")
    (source / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "BertTokenizer", "do_lower_case": True,
        "model_input_names": ["input_ids", "attention_mask"],
    }))
    BlipImageProcessor(size={"height": 16, "width": 16}).save(source)
    with torch.random.fork_rng():
        torch.manual_seed(691)
        model = BlipForConditionalGeneration(BlipConfig(**tiny_config())).eval()
    weights = model.state_dict()
    native = "text_decoder.layers.0.cross_attn.self.k.weight"
    weights["text_decoder.bert.encoder.layer.0.crossattention.self.key.weight"] = weights.pop(native)
    bias = torch.arange(64, dtype=torch.float32) / 64
    weights.pop("text_decoder.lm_head.bias")
    weights["text_decoder.cls.predictions.bias"] = bias
    weights["text_decoder.cls.predictions.decoder.bias"] = -bias
    model.save(source, state_dict=weights)
    return source, bias


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_quantized_caption_round_trip_with_checkpoint_aliases(checkpoint, tmp_path, quantizer):
    from PIL import Image

    source, bias = checkpoint
    config = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=quantizer is GPTQConfig))
    config.fallback = None
    wrapper = GPTQModel.load(source, quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert type(wrapper) is BlipQModel
    assert wrapper.processor.tokenizer.__class__.__module__.startswith("tokenicer.")
    images = [Image.new("RGB", (20, 15), color) for color in ("orange", "green")]
    captions = ["Two birds stand on a rock.", "This picture shows two birds on a rock."]
    rows = [wrapper.processor(images=image, text=caption, return_tensors="pt")
            for image, caption in zip(images, captions, strict=True)]
    assert rows[0].input_ids[0, :3].tolist() == [2, 7, 8]
    assert "token_type_ids" not in rows[0]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    wrapper.save(destination)
    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    assert packed.model.get_input_embeddings().weight is packed.model.get_output_embeddings().weight
    torch.testing.assert_close(packed.model.get_output_embeddings().bias, bias.bfloat16(), rtol=0, atol=0)
    decoder = packed.model.text_decoder
    assert all(sum(hasattr(module, "qweight") for module in layer.modules()) == 10 for layer in decoder.layers)
    with torch.no_grad():
        logits = packed.model(**rows[0]).logits
        tokens = packed.generate(**rows[0], max_new_tokens=3, num_beams=2)
    assert torch.isfinite(logits).all()
    assert tokens.shape[0] == 1


@pytest.mark.parametrize("reduction", ["mean", "none", "sum"])
def test_caption_targets_and_reduction_match_shifted_cross_entropy(reduction):
    options = tiny_config()
    options["text_config"]["label_smoothing"] = 0.15
    decoder = BlipForConditionalGeneration(BlipConfig(**options)).eval().text_decoder
    tokens = torch.tensor([[5, 11, 13, 3], [5, 19, 3, 0]])
    targets = torch.tensor([[11, 13, 3, 42], [19, 3, -100, -100]])
    result = decoder(tokens, labels=tokens, shift_labels=targets, reduction=reduction)
    expected = torch.nn.functional.cross_entropy(
        result.logits.transpose(1, 2), targets, label_smoothing=0.15, reduction=reduction,
    )
    if reduction == "none":
        expected = expected.sum(1)
    torch.testing.assert_close(result.loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(result.loss.sum(), result.logits)[0],
        torch.autograd.grad(expected.sum(), result.logits)[0],
    )


@torch.no_grad()
def test_caption_selection_keeps_positions_within_each_prompt():
    decoder = BlipForConditionalGeneration(BlipConfig(**tiny_config())).eval().text_decoder
    tokens = torch.tensor([[5, 11, 13, 3], [5, 19, 3, 0]])
    full = decoder(tokens).logits
    columns = torch.tensor([[1, 2], [2, 0]])
    expected = torch.stack([full[i, row] for i, row in enumerate(columns)])
    actual = decoder(tokens, logits_to_keep=columns).logits
    torch.testing.assert_close(actual, expected)
    valid = tokens.ne(0)
    torch.testing.assert_close(decoder(tokens, logits_to_keep=valid).logits, full[valid])
    targets = torch.tensor([[13, 3], [-100, 19]])
    scored = decoder(tokens, labels=tokens, shift_labels=targets, logits_to_keep=columns)
    torch.testing.assert_close(scored.loss, torch.nn.functional.cross_entropy(expected.transpose(1, 2), targets))


@torch.no_grad()
def test_caption_cross_attention_retains_all_image_keys_with_causal_decoder():
    decoder = BlipForConditionalGeneration(BlipConfig(**tiny_config())).eval().text_decoder
    tokens = torch.tensor([[5, 11, 13, 3], [5, 19, 7, 3]])
    features = torch.randn(2, 8, 48)
    full = decoder(tokens, encoder_hidden_states=features, use_cache=False)
    causal = decoder(tokens, encoder_hidden_states=features, use_cache=False, is_causal=True)
    torch.testing.assert_close(causal.logits, full.logits)
    changed = tokens.clone()
    changed[:, -1] = 9
    prefix = decoder(changed, encoder_hidden_states=features, use_cache=False, is_causal=True)
    torch.testing.assert_close(prefix.logits[:, :-1], full.logits[:, :-1])


@torch.no_grad()
def test_caption_cross_padding_shares_one_row_and_ignores_padded_features():
    decoder = BlipForConditionalGeneration(BlipConfig(**tiny_config())).eval().text_decoder
    tokens = torch.tensor([[5, 11, 13, 3], [5, 19, 7, 3]])
    features = torch.randn(2, 8, 48)
    valid = torch.arange(8)[None] < torch.tensor([[5], [7]])
    shapes = []
    hook = decoder.layers[0].cross_attn.self.register_forward_pre_hook(
        lambda module, args, kwargs: shapes.append(kwargs["attention_mask"].shape), with_kwargs=True,
    )
    try:
        padded = decoder(tokens, encoder_hidden_states=features, encoder_attention_mask=valid).logits
    finally:
        hook.remove()
    assert shapes == [(2, 1, 1, 8)]
    for row, length in enumerate((5, 7)):
        trimmed = decoder(tokens[row:row + 1], encoder_hidden_states=features[row:row + 1, :length]).logits
        torch.testing.assert_close(padded[row], trimmed[0])


def retrieval_config():
    return tiny_config(architectures=["BlipForImageTextRetrieval"], image_text_hidden_size=16,
                       attn_implementation="eager")


@torch.no_grad()
def test_retrieval_scores_with_padding_and_independent_queries():
    transformers = pytest.importorskip("transformers")
    reference = transformers.BlipForImageTextRetrieval(transformers.BlipConfig(**retrieval_config())).eval()
    model = BlipForImageTextRetrieval(BlipConfig(**retrieval_config())).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    pixels = torch.randn(2, 3, 16, 16)
    ids = torch.tensor([[2, 7, 8, 3], [2, 11, 3, 0]])
    for paired in (True, False):
        inputs = {"input_ids": ids, "attention_mask": ids.ne(0), "pixel_values": pixels if paired else pixels[:1],
                      "use_itm_head": paired}
        expected = reference(**inputs)
        actual = model(**inputs)
        for key in ("itm_score", "last_hidden_state", "question_embeds"):
            torch.testing.assert_close(actual[key], expected[key])


def vqa_config():
    config = tiny_config(architectures=["BlipForQuestionAnswering"], attn_implementation="eager")
    config["vision_config"]["hidden_size"] = config["text_config"]["encoder_hidden_size"] = 32
    return config


def feature_config():
    return tiny_config(architectures=["BlipModel"], projection_dim=16,
                       logit_scale_init_value=1.5, attn_implementation="eager")


@torch.no_grad()
def test_paired_features_preserve_unprojected_tower_outputs():
    transformers = pytest.importorskip("transformers")
    reference = transformers.BlipModel(transformers.BlipConfig(**feature_config())).eval()
    model = BlipModel(BlipConfig(**feature_config())).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    pixels = torch.randn(2, 3, 16, 16)
    ids = torch.tensor([[2, 7, 8, 3], [2, 11, 3, 0]])
    mask = ids.ne(0)
    for count in (1, 2):
        args = {"input_ids": ids, "attention_mask": mask, "pixel_values": pixels[:count], "return_loss": count == 2}
        actual = model(**args)
        expected = reference(**args)
        for key in ("text_embeds", "image_embeds", "logits_per_text", "logits_per_image", "loss"):
            torch.testing.assert_close(actual.get(key), expected.get(key))
        for key in ("text_model_output", "vision_model_output"):
            torch.testing.assert_close(actual[key].pooler_output, expected[key].pooler_output)
    torch.testing.assert_close(model.get_text_features(ids, mask).pooler_output,
                               reference.get_text_features(ids, mask).pooler_output)
    torch.testing.assert_close(model.get_image_features(pixels).pooler_output,
                               reference.get_image_features(pixels).pooler_output)


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize(("model_class", "config_factory"), [
    (BlipForImageTextRetrieval, retrieval_config),
    (BlipForQuestionAnswering, vqa_config),
    (BlipModel, feature_config),
])
def test_vision_packed_reload(checkpoint, tmp_path, quantizer, model_class, config_factory):
    from gptqmodel import DtypeConfig, HubConfig

    source, _ = checkpoint
    model = model_class(BlipConfig(**config_factory())).eval()
    weights = model.state_dict()
    tower = "text_model" if model_class is BlipModel else "text_encoder"
    weights[f"{tower}.encoder.layer.0.crossattention.self.key.weight"] = weights.pop(
        f"{tower}.layers.0.cross_attn.self.k.weight"
    )
    model.save(source, state_dict=weights)
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    config = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=quantizer is GPTQConfig))
    wrapper = GPTQModel.load(source, quantization=config, **options)
    rows = [{"pixel_values": torch.randn(1, 3, 16, 16)} for _ in range(2)]
    if quantizer is GPTQConfig:
        rows[1] = {"pixel_values": torch.randn(1, 3, 24, 16), "interpolate_pos_encoding": torch.tensor([True])}
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapper.save(tmp_path / "packed")
    loaded = GPTQModel.load(tmp_path / "packed", placement=PlacementConfig(device="cpu"), **options)
    assert sum(hasattr(layer, "qweight") for layer in loaded.model.vision_model.modules()) == 8
    assert not any(hasattr(layer, "qweight") for layer in getattr(loaded.model, tower).modules())
    with torch.no_grad():
        if model_class is BlipModel:
            inputs = {"input_ids": torch.tensor([[2, 7, 3]]), "pixel_values": rows[0]["pixel_values"].bfloat16()}
            scores = loaded.model(**inputs).logits_per_text
            assert torch.isfinite(scores).all()
            torch.testing.assert_close(scores, wrapper.model(**inputs).logits_per_text, atol=0, rtol=0)
            return
        if model_class is BlipForQuestionAnswering:
            inputs = {"input_ids": torch.tensor([[2, 7, 3]]), "pixel_values": rows[0]["pixel_values"].bfloat16()}
            assert torch.equal(loaded.model.generate(**inputs, max_new_tokens=3),
                               wrapper.model.generate(**inputs, max_new_tokens=3))
            return
        for paired in (True, False):
            inputs = {"input_ids": torch.tensor([[2, 7, 3]]), "pixel_values": rows[0]["pixel_values"].bfloat16(),
                          "use_itm_head": paired}
            actual = loaded.model(**inputs).itm_score
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual, wrapper.model(**inputs).itm_score, atol=0, rtol=0)


@torch.no_grad()
def test_vqa_padded_questions():
    transformers = pytest.importorskip("transformers")
    reference = transformers.BlipForQuestionAnswering(transformers.BlipConfig(**vqa_config())).eval()
    model = BlipForQuestionAnswering(BlipConfig(**vqa_config())).eval()
    weights = {checkpoint_key(k): v for k, v in reference.state_dict().items()}
    alias = weights.pop("text_decoder.cls.predictions.decoder.bias")
    torch.testing.assert_close(alias, weights["text_decoder.lm_head.bias"])
    model.load_state_dict(weights, strict=True)
    ids = torch.tensor([[2, 7, 8, 3], [2, 11, 3, 0]])
    inputs = {"input_ids": ids, "attention_mask": ids.ne(0), "pixel_values": torch.randn(2, 3, 16, 16)}
    answers = torch.tensor([[5, 12, 3], [5, 11, 3]])
    expected = reference(**inputs, labels=answers)
    actual = model(**inputs, labels=answers)
    for key in ("loss", "image_embeds", "last_hidden_state"):
        torch.testing.assert_close(actual[key], expected[key])
    assert torch.equal(model.generate(**inputs, max_new_tokens=4), reference.generate(**inputs, max_new_tokens=4))


def test_blip_defaults_to_eager_and_rejects_sdpa():
    for model_cls in (BlipForConditionalGeneration, BlipForImageTextRetrieval, BlipForQuestionAnswering):
        config = vqa_config() if model_cls is BlipForQuestionAnswering else tiny_config()
        config = {**config, "architectures": [model_cls.__name__]}
        config.pop("attn_implementation", None)
        model = model_cls(BlipConfig(**config))
        assert model.config.resolved_attn == "eager"
        with pytest.raises(ValueError, match="does not support"):
            model_cls(BlipConfig(**{**config, "attn_implementation": "sdpa"}))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_blip_half_precision_matches_reference(dtype):
    transformers = pytest.importorskip("transformers")
    options = tiny_config()
    reference = transformers.BlipForConditionalGeneration(transformers.BlipConfig(**options)).eval()
    model = BlipForConditionalGeneration(BlipConfig(**options)).eval()
    supported = model.state_dict()
    model.load_state_dict(
        {checkpoint_key(k): v for k, v in reference.state_dict().items() if checkpoint_key(k) in supported},
        strict=True,
    )
    reference = reference.to(dtype)
    model = model.to(dtype)
    torch.manual_seed(17)
    pixels = (torch.randn(2, 3, 16, 16) * 4).to(dtype)
    input_ids = torch.tensor([[2, 7, 8, 9, 3], [2, 10, 3, 0, 0]])
    inputs = {
        "pixel_values": pixels, "input_ids": input_ids, "attention_mask": input_ids.ne(0),
        "output_attentions": True,
    }
    expected = reference(**inputs)
    actual = model(**inputs)
    for name in ("logits", "image_embeds", "attentions"):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), atol=0, rtol=0)


@torch.no_grad()
def test_vqa_ignored_answer_labels_are_not_embedded():
    model = BlipForQuestionAnswering(BlipConfig(**vqa_config())).eval()
    labels = torch.tensor([[5, 12, 3], [5, 3, -100]])
    inputs = {
        "input_ids": torch.tensor([[2, 7, 3], [2, 11, 3]]),
        "pixel_values": torch.randn(2, 3, 16, 16),
        "decoder_attention_mask": labels.ne(-100),
        "labels": labels,
    }
    expected = model(**inputs, decoder_input_ids=labels.masked_fill(labels == -100, 0))
    actual = model(**inputs)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    assert labels[1, -1] == -100


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_blip_vision_standalone_reload(tmp_path, quantizer):
    from gptqmodel import HubConfig
    from gptqmodel.models.ports.blip.configuration import BlipVisionConfig
    from gptqmodel.models.ports.blip.modeling import BlipVisionModel

    native = BlipVisionModel(BlipVisionConfig(**tiny_config()["vision_config"])).eval()
    state = native.state_dict()
    key = "encoder.layers.0.self_attn.fused_qkv.weight"
    state[key.replace("fused_qkv", "qkv")] = state.pop(key)
    if quantizer is GPTQConfig:
        state = {"vision_model." + name: value for name, value in state.items()}
    native.save(tmp_path, state_dict=state)
    BlipImageProcessor(size={"height": 16, "width": 16}).save(tmp_path)
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    cpu = PlacementConfig(device="cpu")
    recipe = quantizer(bits=4, group_size=16, placement=cpu, fallback=None, offload=OffloadConfig(enabled=False))
    wrapper = GPTQModel.load(tmp_path, quantization=recipe, **options)
    images = torch.randint(0, 256, (2, 3, 24, 24), dtype=torch.uint8)
    rows = [dict(wrapper.processor(image)) for image in images]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapper.save(tmp_path / "packed")
    loaded = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert {name for name, layer in loaded.model.named_modules() if hasattr(layer, "qweight")} == {
        f"encoder.layers.{index}.{field}" for index in range(2)
        for field in ("self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down")
    }
    with torch.inference_mode():
        pixels = loaded.processor(images).pixel_values.bfloat16()
        expected = wrapper.model(pixels)
        actual = loaded.model(pixels)
        assert actual.last_hidden_state.shape == (2, 5, 48)
        for field in ("last_hidden_state", "pooler_output"):
            torch.testing.assert_close(actual[field], expected[field], atol=0, rtol=0)


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_blip_text_standalone_reload(tmp_path, quantizer):
    from gptqmodel import HubConfig
    from gptqmodel.models.ports.blip.configuration import BlipTextConfig
    from gptqmodel.models.ports.blip.modeling import BlipTextModel

    pooled = quantizer is AWQConfig
    native = BlipTextModel(BlipTextConfig(**tiny_config()["text_config"], add_pooling_layer=pooled)).eval()
    state = native.state_dict()
    state["encoder.layer.0.attention.self.query.weight"] = state.pop("layers.0.self_attn.self.q.weight")
    if not pooled:
        state = {"text_encoder." + name: value for name, value in state.items()}
    native.save(tmp_path, state_dict=state)
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    cpu = PlacementConfig(device="cpu")
    recipe = quantizer(bits=4, group_size=16, placement=cpu, fallback=None, offload=OffloadConfig(enabled=False))
    wrapper = GPTQModel.load(tmp_path, quantization=recipe, **options)
    rows = [{"input_ids": torch.randint(1, 64, (1, 16)), "attention_mask": torch.ones(1, 16, dtype=torch.long)}
            for _ in range(4)]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    wrapper.save(tmp_path / "packed")
    loaded = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert {name for name, layer in loaded.model.named_modules() if hasattr(layer, "qweight")} == {
        f"layers.{index}.{field}" for index in range(2)
        for field in ("self_attn.self.q", "self_attn.self.k", "self_attn.self.v", "self_attn.output.out", "mlp.up", "mlp.down")
    }
    with torch.inference_mode():
        inputs = dict(rows[0], encoder_hidden_states=torch.randn(1, 3, 48, dtype=torch.bfloat16),
                      encoder_attention_mask=torch.tensor([[1, 1, 0]]))
        expected = wrapper.model(**inputs)
        actual = loaded.model(**inputs)
        assert actual.last_hidden_state.shape == (1, 16, 32)
        assert (actual.pooler_output is not None) == pooled
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output, atol=0, rtol=0)


def test_blip_text_masked_conditioning_matches_reference():
    from gptqmodel.models.ports.blip.checkpoint import text_checkpoint_key
    from gptqmodel.models.ports.blip.configuration import BlipTextConfig
    from gptqmodel.models.ports.blip.modeling import BlipTextModel

    transformers = pytest.importorskip("transformers")
    options = dict(tiny_config()["text_config"], attn_implementation="eager")
    reference = transformers.BlipTextModel(transformers.BlipTextConfig(**options)).eval()
    native = BlipTextModel(BlipTextConfig(**options)).eval()
    native.load_state_dict({text_checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    ids = torch.tensor([[2, 7, 3, 0], [2, 8, 9, 3]])
    images = torch.randn(2, 3, 48)
    with torch.inference_mode():
        actual = native(
            input_ids=ids, attention_mask=ids.ne(0), encoder_hidden_states=images,
            encoder_attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]]),
        )
        # The reference ignores encoder_attention_mask. Remove padding from the source directly.
        for row, length in enumerate((2, 3)):
            tokens = ids[row:row + 1]
            expected = reference(
                input_ids=tokens, attention_mask=tokens.ne(0), encoder_hidden_states=images[row:row + 1, :length],
            )
            torch.testing.assert_close(actual.last_hidden_state[row], expected.last_hidden_state[0])
            torch.testing.assert_close(actual.pooler_output[row], expected.pooler_output[0])


def test_blip_text_retrieval_encoder_inventory():
    from gptqmodel.models.definitions.blip import BlipTextQModel
    from gptqmodel.models.ports.blip.configuration import BlipTextConfig
    from gptqmodel.models.ports.blip.modeling import BlipTextModel

    with torch.device("meta"):
        model = BlipTextModel(BlipTextConfig(add_pooling_layer=False))
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    # Salesforce/blip-itm-base-coco, text_encoder tensors only.
    # The legacy checkpoint also stores the nonpersistent position buffer.
    assert "embeddings.position_ids" not in shapes
    shapes["embeddings.position_ids"] = list(model.embeddings.position_ids.shape)
    assert len(shapes) == 317
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "bf726cbb7ea9c1d7c043fc0d16a12a15d7e7c3f4f45eabf3f01590ab421be1d3"
    plan = ModulePlan.from_tree(BlipTextQModel.module_tree)
    for block in model.layers:
        owners = {key.rsplit(".", 1)[0] for key in block.state_dict()}
        specs = [plan.find("cross_attn" if name.startswith("cross_attn.") else name) for name in owners]
        assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
        assert sum(spec.quantize for spec in specs) == 6
        assert not BlipTextQModel.awq_fold_declarations(None, block)
