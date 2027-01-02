# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise instruction-conditioned queries and released FLAN-T5 topology."""

import hashlib
import json
from pathlib import Path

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
from gptqmodel.models.definitions.instructblip import (
    InstructBlipFeaturesQModel,
    InstructBlipQModel,
    InstructBlipVideoQModel,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.blip2.processing import Blip2ImageProcessor
from gptqmodel.models.ports.instructblip import (
    InstructBlipConfig,
    InstructBlipForConditionalGeneration,
    InstructBlipModel,
    InstructBlipProcessor,
    InstructBlipVideoConfig,
    InstructBlipVideoForConditionalGeneration,
)
from gptqmodel.models.ports.instructblip.checkpoint import checkpoint_key
from gptqmodel.models.ports.native.auto import NativeTokenizer


def _settings():
    return {
        "architectures": ["InstructBlipForConditionalGeneration"],
        "num_query_tokens": 3,
        "image_token_index": 18,
        "vision_config": {
            "hidden_size": 32, "intermediate_size": 64, "image_size": 16, "patch_size": 8,
            "num_attention_heads": 4, "num_hidden_layers": 2,
        },
        "qformer_config": {
            "vocab_size": 48, "max_position_embeddings": 32,
            "hidden_size": 48, "intermediate_size": 64, "num_attention_heads": 2, "num_hidden_layers": 2,
        },
        "text_config": {
            "model_type": "t5", "vocab_size": 64, "d_model": 64, "d_ff": 64, "d_kv": 16,
            "num_heads": 4, "num_layers": 2, "feed_forward_proj": "gated-gelu", "dense_act_fn": "gelu",
            "pad_token_id": 0, "eos_token_id": 1, "decoder_start_token_id": 0,
            "tie_word_embeddings": False,
        },
        "tie_word_embeddings": False,
    }


@pytest.mark.parametrize("definition,config_class,model_class", [
    (InstructBlipFeaturesQModel, InstructBlipConfig, InstructBlipModel),
    (InstructBlipQModel, InstructBlipConfig, InstructBlipForConditionalGeneration),
    (InstructBlipVideoQModel, InstructBlipVideoConfig, InstructBlipVideoForConditionalGeneration),
])
def test_released_checkpoint_inventory_and_plan(definition, config_class, model_class):
    fixture = Path(__file__).resolve().parents[1] / "fixtures/ports/instructblip/flan_t5_xl_config.json"
    settings = json.loads(fixture.read_text())
    settings.update(model_type=config_class.model_type, architectures=[model_class.__name__])
    config = config_class.from_dict(settings)
    with torch.device("meta"):
        model = model_class(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if model_class is InstructBlipModel:
        assert len(shapes) == 1362 and model.get_output_embeddings() is None
        assert digest == "f0be22ce8afeaf3153ce137688cb6ca6dc516a83dc12bc737014fcd3277aa483"
    else:
        assert len(shapes) == 1363
        assert digest == "ad294d7f09a1f6f5de3ba03bdc3580e51e130204f179a7b120e6504ca535225d"
        assert model.get_input_embeddings().weight is not model.get_output_embeddings().weight
    plan = ModulePlan.from_tree(definition._resolve_effective_module_tree(model, None))
    for layer in model.language_model.decoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        specs = [plan.find(owner) for owner in owners]
        assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
        assert sum(spec.quantize for spec in specs) == 11
        assert definition.awq_fold_declarations(None, layer) == ()
    assert model.get_decoder() is model.language_model.decoder


@torch.no_grad()
def test_instructblip_features_match_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    options = {**_settings(), "architectures": ["InstructBlipModel"], "attn_implementation": "eager"}
    reference = oracle.InstructBlipModel(oracle.InstructBlipConfig(**options)).eval()
    model = InstructBlipModel(InstructBlipConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    inputs = {
        "pixel_values": torch.linspace(-1, 1, 2 * 3 * 16 * 16).reshape(2, 3, 16, 16),
        "input_ids": torch.tensor([[18, 18, 18, 4, 1], [18, 18, 18, 1, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
        "qformer_input_ids": torch.tensor([[11, 7, 8], [11, 9, 0]]),
        "qformer_attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
        "decoder_input_ids": torch.tensor([[0, 10, 11], [0, 5, 6]]),
    }
    actual, expected = model(**inputs), reference(**inputs)
    assert tuple(actual.keys()) == tuple(expected.keys())
    for key in ("vision_outputs", "qformer_outputs", "language_model_outputs"):
        torch.testing.assert_close(actual[key].last_hidden_state, expected[key].last_hidden_state)
    torch.testing.assert_close(actual.language_model_outputs.encoder_last_hidden_state,
                               expected.language_model_outputs.encoder_last_hidden_state)


@torch.no_grad()
def test_padded_prompts_logits_loss_and_cached_generation_match_reference():
    transformers = pytest.importorskip("transformers")
    options = {**_settings(), "attn_implementation": "eager"}
    reference = transformers.InstructBlipForConditionalGeneration(transformers.InstructBlipConfig(**options)).eval()
    reference.query_tokens.copy_(torch.linspace(-0.31, 0.21, reference.query_tokens.numel()).view_as(reference.query_tokens))
    model = InstructBlipForConditionalGeneration(InstructBlipConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 3 * 16 * 24).reshape(2, 3, 16, 24)
    ids = torch.tensor([[18, 18, 18, 4, 7, 1], [18, 18, 18, 5, 1, 0]])
    query_ids = torch.tensor([[11, 7, 5, 19], [11, 8, 19, 0]])
    targets = torch.tensor([[10, 11, 12, 1], [9, 1, -100, -100]])
    inputs = {"pixel_values": pixels, "input_ids": ids, "attention_mask": ids.ne(0),
                  "qformer_input_ids": query_ids, "qformer_attention_mask": query_ids.ne(0), "interpolate_pos_encoding": True}
    expected = reference(**inputs, labels=targets)
    actual = model(**inputs, labels=targets)
    torch.testing.assert_close(actual.qformer_outputs.last_hidden_state, expected.qformer_outputs.last_hidden_state)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    updated = query_ids.clone()
    updated[0, 1] = 20
    assert not torch.equal(model(**{**inputs, "qformer_input_ids": updated}, labels=targets).logits, actual.logits)
    generation = {"max_new_tokens": 4, "num_beams": 2, "return_dict_in_generate": True,
                  "output_scores": True, "use_cache": True}
    answer = model.generate(**inputs, **generation)
    reference_answer = reference.generate(**inputs, **generation)
    assert torch.equal(answer.sequences, reference_answer.sequences)
    torch.testing.assert_close(answer.scores, reference_answer.scores)


@torch.no_grad()
def test_video_logits_and_cached_generation_match_reference():
    transformers = pytest.importorskip("transformers")
    options = {
        **_settings(),
        "architectures": ["InstructBlipVideoForConditionalGeneration"],
        "video_token_index": 19,
        "attn_implementation": "eager",
    }
    reference = transformers.InstructBlipVideoForConditionalGeneration(transformers.InstructBlipVideoConfig(**options))
    reference.eval()
    reference.query_tokens.copy_(torch.linspace(-0.31, 0.21, reference.query_tokens.numel()).view_as(reference.query_tokens))
    model = InstructBlipVideoForConditionalGeneration(InstructBlipVideoConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    frames = torch.linspace(-1, 1, 2 * 4 * 3 * 16 * 16).reshape(2, 4, 3, 16, 16)
    ids = torch.tensor([[19] * 12 + [8, 4, 1], [19] * 12 + [5, 1, 0]])
    query_ids = torch.tensor([[11, 7, 5, 19], [11, 8, 19, 0]])
    inputs = {
        "pixel_values": frames, "input_ids": ids, "attention_mask": ids.ne(0),
        "qformer_input_ids": query_ids, "qformer_attention_mask": query_ids.ne(0),
    }
    targets = torch.tensor([[10, 11, 12, 1], [9, 1, -100, -100]])
    actual = model(**inputs, labels=targets)
    expected = reference(**inputs, labels=targets)
    torch.testing.assert_close(actual.qformer_outputs.last_hidden_state, expected.qformer_outputs.last_hidden_state)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    for row in range(2):
        clip = {name: tensor[row:row + 1] for name, tensor in inputs.items()}
        torch.testing.assert_close(model(**clip, labels=targets[row:row + 1]).logits, actual.logits[row:row + 1])
    generation = {"max_new_tokens": 4, "num_beams": 2, "return_dict_in_generate": True, "output_scores": True}
    generated = model.generate(**inputs, **generation, use_cache=True)
    uncached = model.generate(**inputs, **generation, use_cache=False)
    expected_generation = reference.generate(**inputs, **generation, use_cache=True)
    assert torch.equal(generated.sequences, uncached.sequences)
    assert torch.equal(generated.sequences, expected_generation.sequences)
    torch.testing.assert_close(generated.scores, uncached.scores)
    torch.testing.assert_close(generated.scores, expected_generation.scores)
    wrong_ids = ids.clone()
    wrong_ids[1, 0] = 18
    with pytest.raises(ValueError, match="visible .* placeholders"):
        model(**{**inputs, "input_ids": wrong_ids})


def _tokenizer_assets(path, prompt_id, image=False):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    path.mkdir(parents=True, exist_ok=True)
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "birds": prompt_id, "two": 7}
    if image:
        vocab["<image>"] = 18
        vocab["<video>"] = 19
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    if image:
        tokenizer.add_special_tokens(["<image>", "<video>"])
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend", "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>",
    }))


@pytest.fixture
def checkpoint(tmp_path):
    source = tmp_path / "release"
    _tokenizer_assets(source, 8, image=True)
    _tokenizer_assets(source / "qformer_tokenizer", 10)
    Blip2ImageProcessor(size={"height": 16, "width": 16}).save(source)
    with torch.random.fork_rng():
        torch.manual_seed(197)
        model = InstructBlipForConditionalGeneration(InstructBlipConfig(**_settings(), video_token_index=19)).eval()
    tensors = model.state_dict()
    text_mlp = "qformer.layers.0.text_mlp.up.weight"
    tensors["qformer.encoder.layer.0.intermediate.dense.weight"] = tensors.pop(text_mlp)
    model.save(source, state_dict=tensors)
    return source


def test_nested_qformer_and_language_assets(checkpoint, tmp_path, monkeypatch):
    from PIL import Image

    _tokenizer_assets(tmp_path, 20, image=True)
    _tokenizer_assets(tmp_path / "qformer_tokenizer", 21)
    options = {"auth": "fixture-marker", "revision": "test-revision", "local_files_only": True}
    source = str(tmp_path)
    subfolder = checkpoint.name
    direct = NativeTokenizer.load(source, subfolder=f"{subfolder}/qformer_tokenizer", **options)
    calls = []
    load = NativeTokenizer.load

    def track_load(src, **kwargs):
        calls.append((src, {key: kwargs.get(key) for key in ("auth", "revision", "local_files_only", "subfolder")}))
        return load(src, **kwargs)

    monkeypatch.setattr(NativeTokenizer, "load", track_load)
    loaded = InstructBlipQModel.loader.load_processor(source, subfolder=subfolder, **options)
    assert calls == [
        (source, {**options, "subfolder": subfolder}),
        (source, {**options, "subfolder": f"{subfolder}/qformer_tokenizer"}),
    ]
    inputs = loaded(images=Image.new("RGB", (20, 16)), text="birds", return_tensors="pt")
    assert inputs.input_ids.tolist() == [[18, 18, 18, 8, 1]]
    assert inputs.qformer_input_ids.tolist() == [[10, 1]]
    assert inputs.qformer_input_ids.tolist() == direct("birds", return_tensors="pt").input_ids.tolist()
    legacy = InstructBlipProcessor(loaded.image_processor, loaded.tokenizer, loaded.qformer_tokenizer, 3, 18)
    torch.testing.assert_close(legacy(images=Image.new("RGB", (20, 16)), text="birds", return_tensors="pt"), inputs)
    saved = tmp_path / "saved-assets"
    loaded.save(saved)
    assert json.loads((saved / "processor_config.json").read_text())["video_token_id"] == 19
    assert "fixture-marker" not in (saved / "qformer_tokenizer/tokenizer_config.json").read_text()
    for auth in (True, " "):
        with pytest.raises((TypeError, ValueError)):
            InstructBlipProcessor.load(source, subfolder=subfolder, auth=auth, local_files_only=True)


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("media, features", [("images", False), ("videos", False), ("images", True)])
def test_pack_save_and_reload_with_two_tokenizers(checkpoint, tmp_path, quantizer, media, features):
    from PIL import Image

    if features:
        config_path = checkpoint / "config.json"
        config = json.loads(config_path.read_text())
        config["architectures"] = ["InstructBlipModel"]
        config_path.write_text(json.dumps(config))
    quant = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=quantizer is GPTQConfig), fallback=None)
    wrapper = GPTQModel.load(checkpoint, quantization=quant, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    image = Image.new("RGB", (28, 19), "blue")
    visual = image if media == "images" else [image, Image.new("RGB", image.size, "green")]
    inputs = wrapper.processor(**{media: visual}, text="birds", return_tensors="pt")
    rows = [{**inputs, "labels": torch.tensor([[7, 8, 1]])}]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    wrapper.save(dst)
    assert (dst / "qformer_tokenizer/tokenizer.json").is_file()
    packed = GPTQModel.load(dst, dtypes=DtypeConfig(compute=torch.bfloat16), placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    processed = packed.processor(**{media: visual}, text="birds", return_tensors="pt")
    assert processed.qformer_input_ids.tolist() == [[10, 1]]
    prefix = [18] * 3 if media == "images" else [19] * 6
    assert processed.input_ids.tolist() == [prefix + [8, 1]]
    torch.testing.assert_close(processed.pixel_values, inputs.pixel_values)
    text = packed.model.language_model
    assert sum(hasattr(module, "qweight") for module in text.decoder.modules()) == 22
    assert not any(hasattr(module, "qweight") for module in packed.model.qformer.modules())
    assert not any(hasattr(module, "qweight") for module in text.encoder.modules())
    with torch.inference_mode():
        if features:
            assert type(packed.model) is InstructBlipModel
            assert not hasattr(text, "lm_head")
            processed["decoder_input_ids"] = torch.tensor([[0, 7, 8]])
            live = wrapper(**processed).language_model_outputs
            restored = packed(**processed).language_model_outputs
            torch.testing.assert_close(restored.last_hidden_state, live.last_hidden_state, atol=0, rtol=0)
            return
        tokens = packed.generate(**processed, max_new_tokens=3)
    assert tokens.shape[0] == 1 and tokens.shape[-1] > 1


def test_video_clip_alignment_and_alias(checkpoint):
    from PIL import Image

    config_path = checkpoint / "config.json"
    config = json.loads(config_path.read_text())
    config.update(model_type="instructblipvideo", architectures=["InstructBlipVideoForConditionalGeneration"])
    config_path.write_text(json.dumps(config))
    wrapper = GPTQModel.load(checkpoint, placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH)
    assert isinstance(wrapper, InstructBlipVideoQModel)
    p = wrapper.processor
    first = [Image.new("RGB", (28, 19), color) for color in ("blue", "red")]
    second = [Image.new("RGB", (32, 20), color) for color in ("green", "gray")]
    pair = p(videos=[first, second], text=["birds", "birds two"], padding=True, return_tensors="pt")
    assert pair.pixel_values.shape == (2, 2, 3, 16, 16)
    assert pair.input_ids[:, :6].tolist() == [[19] * 6, [19] * 6]
    torch.testing.assert_close(pair.pixel_values[0], p(images=first, text="birds", return_tensors="pt").pixel_values[0])
    torch.testing.assert_close(pair.pixel_values[1], p(videos=second, text="birds two", return_tensors="pt").pixel_values[0])
    with pytest.raises(ValueError, match="same frame count"):
        p(videos=[first, second[:1]], text=["birds", "birds two"], padding=True, return_tensors="pt")
    with pytest.raises(ValueError, match="one text prompt per video"):
        p(videos=[first, second], text="birds", return_tensors="pt")
    with pytest.raises(ValueError, match="nonempty"):
        p(videos=[], text="birds")
