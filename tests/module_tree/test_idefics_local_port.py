# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers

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
from gptqmodel.models.definitions.idefics import IdeficsQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.idefics.configuration import IdeficsConfig
from gptqmodel.models.ports.idefics.modeling import IdeficsForVisionText2Text
from gptqmodel.models.ports.idefics.processing import IdeficsImageProcessor, IdeficsProcessor
from gptqmodel.models.ports.native.auto import NativeForImageTextToText, NativeModel, NativeProcessor, NativeTokenizer
from gptqmodel.models.ports.runtime import image_processing_base
from gptqmodel.weight_loader.source import CheckpointSource


PACKED = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}


def _settings():
    return {
        "vocab_size": 32, "additional_vocab_size": 3, "hidden_size": 32, "intermediate_size": 64,
        "num_attention_heads": 4, "num_hidden_layers": 4, "cross_layer_interval": 2, "alpha_initializer": "ones",
        "vision_config": {"embed_dim": 16, "intermediate_size": 48, "image_size": 16, "patch_size": 8,
                          "num_attention_heads": 2, "num_hidden_layers": 1},
        "perceiver_config": {"resampler_depth": 1, "resampler_n_heads": 2, "resampler_n_latents": 3,
                              "resampler_head_dim": 8, "qk_layer_norms_perceiver": True},
        "architectures": ["IdeficsForVisionText2Text"], "use_resampler": True, "qk_layer_norms": True,
        "tie_word_embeddings": False,
    }


def _assets(directory, token_id, image_size):
    directory.mkdir(parents=True, exist_ok=True)
    vocabulary = {f"token{i}": i for i in range(32)}
    for token, index in {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, "bird": token_id}.items():
        del vocabulary[f"token{index}"]
        vocabulary[token] = index
    added = {"<fake_token_around_image>": 32, "<image>": 33, "<end_of_utterance>": 34}
    tokenizer = Tokenizer(models.WordLevel({**vocabulary, **added}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(["<pad>", "<s>", "</s>", "<unk>", *added])
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend", "pad_token": "<pad>", "bos_token": "<s>", "eos_token": "</s>",
        "unk_token": "<unk>", "padding_side": "left",
    }))
    (directory / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "IdeficsImageProcessor", "processor_class": "IdeficsProcessor",
        "image_size": image_size, "image_num_channels": 3,
    }))
    (directory / "config.json").write_text(json.dumps({"model_type": "idefics", **_settings()}))


@pytest.fixture
def checkpoint(tmp_path):
    _assets(tmp_path, token_id=5, image_size=16)
    config = IdeficsConfig(**_settings())
    with torch.random.fork_rng():
        torch.manual_seed(144)
        model = IdeficsForVisionText2Text(config).eval()
    state = dict(model.state_dict())
    renamed = {
        "model.token_embedding.weight": "model.embed_tokens.weight",
        "model.token_embedding.additional_embedding.weight": "model.embed_tokens.additional_embedding.weight",
        "lm_head.additional_output.weight": "lm_head.additional_fc.weight",
        "model.layers.2.gated_cross_attn.cross_attn.k.weight": "model.gated_cross_attn_layers.1.cross_attn.k_proj.weight",
        "model.layers.2.gated_cross_attn.cross_attn.v.weight": "model.gated_cross_attn_layers.1.cross_attn.v_proj.weight",
        "model.layers.2.gated_cross_attn.attn_gate": "model.gated_cross_attn_layers.1.alpha_cross_attn",
        "model.layers.2.gated_cross_attn.mlp_gate": "model.gated_cross_attn_layers.1.alpha_dense",
        "model.perceiver_resampler.layers.0.cross_attn.q_norm.weight":
            "model.perceiver_resampler.blocks.0.0.q_layer_norm.weight",
        "model.vision_model.final_layernorm.weight": "model.vision_model.post_layernorm.weight",
    }
    for native, archived in renamed.items():
        state[archived] = state.pop(native)
    save_file(state, str(tmp_path / "model.safetensors"))
    return model, renamed


def test_released_decoder_plan_and_state_shapes():
    fixture = Path(__file__).resolve().parents[1] / "fixtures/ports/idefics/9b_instruct_config.json"
    config = IdeficsConfig.from_dict(json.loads(fixture.read_text()))
    with torch.device("meta"):
        model = IdeficsForVisionText2Text(config)
    # Preserve the original inventory spelling for the pinned digest.
    shapes = {
        name.replace(".attn_gate", ".attention_gate").replace(".post_attn_layernorm.", ".post_attention_layernorm."):
        list(weight.shape) for name, weight in model.state_dict().items()
    }
    assert len(shapes) == 1015
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "972b32662ac9d2d3b6ae18bbb65fdd0e7d160241204893f1d23a4506e154bf4e"
    plan = ModulePlan.from_tree(IdeficsQModel.module_tree)
    for index, layer in enumerate(model.model.layers):
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert ("gated_cross_attn" in owners) == (index % 4 == 0)
        specs = {owner: plan.find(owner) for owner in owners}
        assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs.values())
        assert {owner for owner, spec in specs.items() if spec.quantize} == PACKED
        assert IdeficsQModel.awq_fold_declarations(None, layer) == ()
    assert plan.find("gated_cross_attn.other.mlp.up") is None


def test_legacy_checkpoint_owners_materialize_directly_and_lazily(checkpoint, tmp_path):
    expected, legacy_names = checkpoint
    direct = IdeficsQModel.loader.load(tmp_path, dtype=torch.float32)
    with torch.device("meta"):
        shell = IdeficsQModel.loader.build(direct.config)
    source = CheckpointSource.load(
        src=tmp_path, config=direct.config, target_model=shell, module_tree=IdeficsQModel.module_tree,
        checkpoint_aliases=IdeficsQModel.get_lazy_checkpoint_aliases(direct.config),
        checkpoint_key_for_load=IdeficsQModel.checkpoint_key_for_lazy_load,
    )
    assert source is not None
    for name in legacy_names:
        module_path, _, parameter = name.rpartition(".")
        owner = shell.get_submodule(module_path)
        if owner.get_parameter(parameter).is_meta:
            source.materialize_submodule(target_model=shell, target_submodule=owner, device=torch.device("cpu"))
        for model in (direct, shell):
            assert torch.equal(model.get_parameter(name), expected.get_parameter(name)), name
    assert direct.lm_head.weight is not direct.model.token_embedding.weight
    assert direct.lm_head.additional_output.weight is not direct.model.token_embedding.additional_embedding.weight


def test_native_task_load_resolves_released_gate_names(checkpoint, tmp_path):
    expected, _ = checkpoint
    model, report = NativeForImageTextToText.load(tmp_path, dtype=torch.float32, output_loading_info=True)
    assert not report["missing_keys"] and not report["unexpected_keys"]
    full_state = model.state_dict()
    bare_state = NativeModel.load(tmp_path, dtype=torch.float32).state_dict()
    for name, tensor in expected.state_dict().items():
        assert torch.equal(full_state[name], tensor), name
        if name.startswith("model."):
            local_name = name.removeprefix("model.")
            assert torch.equal(bare_state[local_name], tensor), name


def test_nested_tokenizer_and_image_assets(tmp_path, monkeypatch):
    folder = "versions/selected"
    _assets(tmp_path, token_id=8, image_size=24)
    _assets(tmp_path / folder, token_id=5, image_size=16)
    options = {"auth": "fixture-credential", "revision": "asset-revision", "local_files_only": True, "subfolder": folder}
    tokenizer_reads = []
    image_reads = []
    load_tokenizer, resolve_image = NativeTokenizer.load, image_processing_base.cached_file

    def track_tokenizer(src, **kwargs):
        tokenizer_reads.append((src, {key: kwargs.get(key) for key in options}))
        return load_tokenizer(src, **kwargs)

    def track_image(src, filename, **kwargs):
        image_reads.append((src, filename, {key: kwargs.get(key) for key in ("token", "revision", "local_files_only", "subfolder")}))
        return resolve_image(src, filename, **kwargs)

    monkeypatch.setattr(NativeTokenizer, "load", track_tokenizer)
    monkeypatch.setattr(image_processing_base, "cached_file", track_image)
    source = str(tmp_path)
    processor = NativeProcessor.load(source, **options)
    definition_processor = IdeficsQModel.loader.load_processor(source, **options)
    direct = IdeficsImageProcessor.load(source, **options)
    tokenizer = NativeTokenizer.load(source, **options)
    assert isinstance(processor, IdeficsProcessor)
    assert isinstance(definition_processor, IdeficsProcessor)
    assert tokenizer_reads == [(source, options)] * 3
    assert tokenizer.encode("bird", add_special_tokens=False) == [5]
    image_options = {key: value for key, value in options.items() if key != "auth"} | {"token": options["auth"]}
    assert (source, "preprocessor_config.json", image_options) in image_reads
    assert all(src == source and kwargs == image_options for src, _, kwargs in image_reads)
    image = Image.new("RGB", (21, 12), "blue")
    batch = processor(text=[[image, image, "bird", "bird"], ["bird"]], add_end_of_utterance_token=True)
    assert batch.input_ids.tolist() == [[1, 32, 33, 32, 33, 32, 5, 34, 5], [0] * 7 + [1, 5]]
    through_definition = definition_processor(text=[[image, image, "bird", "bird"], ["bird"]], add_end_of_utterance_token=True)
    for key, tensor in batch.items():
        assert torch.equal(tensor, through_definition[key])
    assert batch.pixel_values.shape == (2, 2, 3, 16, 16)
    assert torch.equal(direct(image, return_tensors="pt")["pixel_values"][0], batch.pixel_values[0, 1])
    assert batch.image_attention_mask[0].long().tolist() == [
        [0, 0], [0, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1],
    ]
    assert not batch.image_attention_mask[1].any()
    eos_batch = processor(text=[image, "bird</s>bird", image, "bird"])
    eos = eos_batch.input_ids[0].eq(2).nonzero().item()
    assert eos_batch.image_attention_mask[0, eos, 0] and not eos_batch.image_attention_mask[0, eos + 1].any()
    saved = tmp_path / "saved"
    processor.save(saved)
    assert "fixture-credential" not in (saved / "tokenizer_config.json").read_text()
    for invalid in (True, " "):
        with pytest.raises((TypeError, ValueError), match="auth must be"):
            NativeProcessor.load(source, **{**options, "auth": invalid})


@torch.inference_mode()
def test_images_route_and_cache_preserve_conditioning(checkpoint, tmp_path):
    model, _ = checkpoint
    processor = IdeficsProcessor.load(tmp_path)
    blue = Image.new("RGB", (22, 20), "blue")
    red = Image.new("RGB", (18, 20), "red")
    inputs = dict(processor(text=[[blue, "bird", red, "bird"], ["bird"]]))
    result = model(**inputs, use_cache=True)
    assert result.logits.shape == (*inputs["input_ids"].shape, 35)
    tokens = {key: value for key, value in inputs.items() if key != "pixel_values"}
    vision = result.image_outputs.last_hidden_state
    latents = result.perceiver_embeddings
    for route in ({"image_encoder_embeddings": vision}, {"perceiver_embeddings": latents}):
        torch.testing.assert_close(model(**tokens, **route, use_cache=False).logits, result.logits)
    changed = model(**tokens, pixel_values=inputs["pixel_values"].flip(1), use_cache=False).logits
    assert not torch.allclose(changed[0], result.logits[0])
    torch.testing.assert_close(changed[1], result.logits[1])
    text_only = model(input_ids=tokens["input_ids"][1:], attention_mask=tokens["attention_mask"][1:]).logits
    torch.testing.assert_close(text_only, result.logits[1:])
    next_ids = torch.tensor([[5], [6]])
    mask = tokens["image_attention_mask"]
    extended = {**tokens, "input_ids": torch.cat([tokens["input_ids"], next_ids], dim=1),
                "attention_mask": torch.cat([tokens["attention_mask"], torch.ones_like(next_ids)], dim=1),
                "image_attention_mask": torch.cat([mask, mask[:, -1:]], dim=1)}
    cached = model(**{**extended, "input_ids": next_ids, "image_attention_mask": mask[:, -1:]},
                   perceiver_embeddings=latents, cache=result.cache, use_cache=True)
    assert cached.cache.get_seq_length() == extended["input_ids"].size(1)
    torch.testing.assert_close(cached.logits, model(**extended, perceiver_embeddings=latents).logits[:, -1:])
    generate = {"num_beams": 2, "max_new_tokens": 3, "suppress_tokens": [2]}
    for use_cache in (True, False):
        expected = model.generate(**inputs, **generate, use_cache=use_cache)
        actual = model.generate(**tokens, perceiver_embeddings=latents.flatten(0, 1), **generate, use_cache=use_cache)
        assert torch.equal(expected, actual)


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_pack_and_reload_dense_gates(checkpoint, tmp_path, quantizer):
    config = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=quantizer is GPTQConfig), fallback=None)
    wrapper = GPTQModel.load(tmp_path, quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    inputs = wrapper.processor(text=[Image.new("RGB", (23, 19), "blue"), "bird"])
    wrapper.quantize(CalibrationConfig(dataset=[dict(inputs)], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    path = tmp_path / "packed"
    wrapper.save(path)
    packed = GPTQModel.load(path, placement=PlacementConfig(device="cpu"), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    assert packed.processor.tokenizer.convert_tokens_to_ids("<image>") == 33
    for layer in packed.model.model.layers:
        assert {name for name, module in layer.named_modules() if hasattr(module, "qweight")} == PACKED
    for path in ("model.vision_model", "model.perceiver_resampler", "lm_head"):
        assert not any(hasattr(module, "qweight") for module in packed.model.get_submodule(path).modules())
    expected, _ = checkpoint
    for name in ("model.layers.2.gated_cross_attn.cross_attn.k.weight",
                 "model.layers.2.gated_cross_attn.mlp.up.weight", "lm_head.additional_output.weight"):
        torch.testing.assert_close(packed.model.get_parameter(name), expected.get_parameter(name).to(torch.bfloat16))
    with torch.inference_mode():
        assert packed.generate(**inputs, max_new_tokens=2).size(1) > inputs.input_ids.size(1)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_idefics_norms_preserve_reference_precision(dtype):
    from transformers.models.idefics.modeling_idefics import IdeficsRMSNorm

    model = IdeficsForVisionText2Text(IdeficsConfig(**_settings())).eval().model
    layer = model.layers[0]
    gated = layer.gated_cross_attn
    for norm in (
        layer.input_layernorm, layer.post_attn_layernorm,
        gated.input_layernorm, gated.post_attn_layernorm,
        gated.cross_attn.q_norm, gated.cross_attn.k_norm, model.norm,
    ):
        width = norm.weight.numel()
        ref = IdeficsRMSNorm(width, eps=model.config.rms_norm_eps)
        gain = torch.linspace(0.41, 1.39, width)
        norm.weight.copy_(gain)
        ref.weight.copy_(gain)
        states = torch.linspace(-1.3, 2.9, 3 * width).reshape(1, 3, width).to(dtype)
        torch.testing.assert_close(norm(states), ref(states), atol=0, rtol=0)


@pytest.mark.parametrize(
    "device, dtype",
    [
        ("cpu", torch.float32),
        pytest.param("cuda", torch.bfloat16, marks=pytest.mark.skipif(
            not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="requires CUDA BF16",
        )),
    ],
)
@torch.inference_mode()
def test_idefics_mixed_image_visibility_matches_reference(device, dtype):
    from transformers import IdeficsConfig as ReferenceConfig
    from transformers import IdeficsForVisionText2Text as ReferenceModel

    from gptqmodel.models.ports.idefics.checkpoint import normalize_checkpoint_state

    reference_config = ReferenceConfig(**_settings())
    config = IdeficsConfig(**_settings())
    reference_config._attn_implementation = config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(118)
        reference = ReferenceModel(reference_config).eval()
        model = IdeficsForVisionText2Text(config).eval()
        latents = torch.randn(4, 3, 16).to(device=device, dtype=dtype)
    weights = normalize_checkpoint_state(reference.state_dict(), config)
    model.load_state_dict(weights, strict=True)
    model = model.to(device, dtype=dtype)
    reference = reference.to(device, dtype=dtype)
    ids = torch.tensor([[1, 33, 5, 33, 7], [1, 2, 2, 5, 9]], device=device)
    visibility = torch.tensor([[[0, 0], [1, 0], [1, 0], [0, 1], [1, 1]], [[0, 0]] * 5], device=device)
    opts = {"input_ids": ids, "image_attention_mask": visibility, "perceiver_embeddings": latents, "use_cache": False}
    reference_opts = {**opts, "perceiver_embeddings": latents.unflatten(0, (ids.size(0), visibility.size(-1)))}
    torch.testing.assert_close(model(**opts).logits, reference(**reference_opts).logits, atol=0, rtol=0)


def test_attn_gate_native_alias():
    prefix = "model.layers.2.gated_cross_attn."
    for rename in (IdeficsQModel.checkpoint_key_for_load, IdeficsQModel.checkpoint_key_for_lazy_load):
        assert rename(prefix + "attention_gate") == prefix + "attn_gate"
        assert rename(prefix + "attn_gate") == prefix + "attn_gate"
