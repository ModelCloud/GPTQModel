# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Black-box checks for the clean-room dots.ocr port."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from gptqmodel import (
    BACKEND,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQModel,
    OffloadConfig,
    PlacementConfig,
    QuantizeConfig,
    RemoteCodeConfig,
)
from gptqmodel.models.definitions.dots_ocr import DotsOCRQModel
from gptqmodel.models.ports.dots_ocr import (
    DotsImageProcessor,
    DotsOCRConfig,
    DotsOCRForCausalLM,
    DotsOCRTokenizer,
    DotsVisionConfig,
    DotsVLProcessor,
)
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.quantization.config import FORMAT, AWQConfig
from gptqmodel.utils.safe import safetensors_save_file


FIXTURES = Path(__file__).resolve().parent / "fixtures" / "cleanroom" / "dots_ocr"
ARTIFACTS = Path(__file__).resolve().parents[1].parent / "test-artifacts"
ATOL = {"vision": 1e-5, "logits": 2e-5, "processor": 1e-6}


def _tensors(name: str) -> dict[str, torch.Tensor]:
    return load_file(str(FIXTURES / f"{name}.safetensors"))


@contextmanager
def _artifact_dir(name: str):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS / f"{name}-{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _close(actual, expected, *, kind: str):
    tol = ATOL[kind]
    assert torch.isfinite(actual).all(), "non-finite value"
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def _load_fixture_model(attn_implementation="eager"):
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix="dots-ocr-model-", dir=ARTIFACTS))
    try:
        shutil.copy2(FIXTURES / "config.json", staged / "config.json")
        shutil.copy2(FIXTURES / "weights.safetensors", staged / "model.safetensors")
        model, info = DotsOCRQModel.loader.load(
            staged,
            attn_implementation=attn_implementation,
            dtype=torch.float32,
            output_loading_info=True,
        )
    finally:
        shutil.rmtree(staged, ignore_errors=True)
    assert not any(info.values()), info
    assert type(model) is DotsOCRForCausalLM
    assert type(model.config) is DotsOCRConfig
    return model.eval()


def _cache_values(cache, layer: int, kind: str) -> torch.Tensor:
    return getattr(cache.layers[layer], kind)


def _before_cache(cache, layers: int):
    return {
        f"{layer}{name}": _cache_values(cache, layer, kind).clone()
        for layer in range(layers)
        for name, kind in (("K", "keys"), ("V", "values"))
    }


def _assert_cache(cache, expected: dict[str, torch.Tensor], prefix: str, layers: int):
    for layer in range(layers):
        for name, kind in (("K", "keys"), ("V", "values")):
            _close(
                _cache_values(cache, layer, kind),
                expected[f"{prefix}{layer}{name}"],
                kind="logits",
            )


def _greedy_kwargs():
    return {
        "max_new_tokens": 3,
        "do_sample": False,
        "pad_token_id": 0,
        "eos_token_id": None,
    }


def _synthetic_tokenizer() -> TokenizersBackend:
    vocab = {
        "A": 32,
        "B": 33,
        "<|imgpad|>": 151665,
        "<|img|>": 151666,
        "<|endofimg|>": 151667,
        "<|user|>": 151668,
        "<|endofuser|>": 151669,
        "<|assistant|>": 151670,
        "<|endofassistant|>": 151671,
        "<|system|>": 151672,
        "<|endofsystem|>": 151673,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="A"))
    backend.pre_tokenizer = Whitespace()
    return TokenizersBackend(
        tokenizer_object=backend,
        vocab=vocab,
        unk_token="A",
        additional_special_tokens=[token for token in vocab if token.startswith("<|")],
    )


def test_released_defaults_and_tiny_config():
    config = DotsOCRConfig()
    assert config.model_type == "dots_ocr"
    assert config.vocab == 151936
    assert config.hidden_size == 1536
    assert config.intermediate_size == 8960
    assert config.layers_hidden == 28
    assert config.attn_heads == 12
    assert config.kv_heads == 2
    assert config.head_dim == 128
    assert config.max_position_embeddings == 131072
    assert config.rms_norm_eps == 1e-6
    assert config.attention_dropout == 0
    assert config.tie_word_embeddings is False
    assert config.use_sliding_window is False
    assert config.layer_types == ["full_attention"] * 28
    assert config.rope_parameters["rope_type"] == "default"
    assert config.rope_parameters["rope_theta"] == 1_000_000.0

    vision = config.vision_config
    assert type(vision) is DotsVisionConfig
    assert vision.model_type == "dots_vit"
    assert vision.embed_dim == 1536
    assert vision.hidden_size == 1536
    assert vision.intermediate_size == 4224
    assert vision.layers_hidden == 42
    assert vision.attn_heads == 12
    assert vision.channels == 3
    assert vision.patch_size == 14
    assert vision.spatial_merge_size == 2
    assert vision.temporal_patch_size == 1
    assert vision.post_norm is True
    assert vision.rms_norm_eps == 1e-5
    assert vision.use_bias is False
    assert vision.is_causal is False
    assert vision.init_merger_std == 0.02
    assert vision._attn_implementation == "sdpa"

    tiny = DotsOCRConfig.load(FIXTURES)
    assert tiny.vocab == 64
    assert tiny.hidden_size == 32
    assert tiny.vision_config.embed_dim == 24
    assert tiny.vision_config.hidden_size == 32
    assert tiny.vision_config.attn_heads == 3
    assert tiny.vision_config._attn_implementation == "eager"


def _released_inventory_key(name):
    if name.startswith("model.token_embedding."):
        return name.replace("model.token_embedding.", "model.embed_tokens.", 1)
    if name.startswith("vision_tower.patch_embedding."):
        return name.replace("vision_tower.patch_embedding.", "vision_tower.patch_embed.patchifier.", 1)
    if name.startswith("vision_tower.final_layernorm."):
        return name.replace("vision_tower.final_layernorm.", "vision_tower.post_trunk_norm.", 1)
    if name.startswith("vision_tower.layers."):
        _, _, index, tail = name.split(".", 3)
        prefixes = {
            "self_attn.fused_qkv.": "attn.qkv.",
            "self_attn.out.": "attn.proj.",
            "input_layernorm.": "norm1.",
            "post_attn_layernorm.": "norm2.",
            "mlp.gate.": "mlp.fc1.",
            "mlp.up.": "mlp.fc3.",
            "mlp.down.": "mlp.fc2.",
        }
        for canonical, released in prefixes.items():
            if tail.startswith(canonical):
                return f"vision_tower.blocks.{index}.{released}{tail[len(canonical):]}"
    if name.startswith("model.layers."):
        container, projection = name.split(".")[3:5]
        if container == "self_attn" and projection in ("q", "k", "v", "out"):
            release_leaf = "o" if projection == "out" else projection
            return name.replace(f".self_attn.{projection}.", f".self_attn.{release_leaf}_proj.", 1)
        if container == "mlp":
            return name.replace(f".mlp.{projection}.", f".mlp.{projection}_proj.", 1)
    return name


def test_released_checkpoint_inventory_matches_spec_digest():
    config = DotsOCRConfig()
    with torch.device("meta"):
        model = DotsOCRForCausalLM(config)
    rows = []
    byte_count = 0
    for name, tensor in model.state_dict().items():
        released = _released_inventory_key(name)
        dimensions = "[" + ", ".join(str(dim) for dim in tensor.shape) + "]"
        rows.append(f"{released}{dimensions}\n")
        byte_count += tensor.numel() * 2
    rows.sort()
    payload = "".join(rows).encode("utf-8")
    assert len(rows) == 643
    assert byte_count == 6_078_358_528
    assert hashlib.sha256(payload).hexdigest() == (
        "42c6cc911c9aeda77f83f318dea3f0705144ba8254126ecbd820fbf3afc591cf"
    )


@pytest.mark.parametrize("invalid", [
    {"use_sliding_window": True},
    {"num_attention_heads": 0},
    {"layer_types": ["sliding_attention"]},
    {"rope_scaling": {"rope_type": "yarn", "factor": 2.0}},
    {"vision_config": {"spatial_merge_size": 3}},
    {"vision_config": {"temporal_patch_size": 2}},
])
def test_invalid_config_rejected(invalid):
    values = {"num_hidden_layers": 2, **invalid}
    if "layer_types" in invalid:
        values["layer_types"] = ["sliding_attention", "full_attention"]
    with pytest.raises(ValueError):
        DotsOCRConfig(**values)


@torch.no_grad()
def test_fixture_text_embeddings_forward_cache_decode_and_offsets():
    inputs = _tensors("inputs")
    expected = _tensors("expected")
    ids = inputs["text.input_ids"]
    mask = inputs["text.attention_mask"]
    model = _load_fixture_model()

    embeds = model.get_input_embeddings()(ids)
    _close(embeds, expected["text.embedding"], kind="vision")

    prefill = model(
        input_ids=ids,
        attention_mask=mask,
        use_cache=True,
        output_hidden_states=True,
    )
    _close(prefill.logits, expected["text.prefill"], kind="logits")
    assert prefill.hidden_states is not None
    assert len(prefill.hidden_states) == model.config.layers_hidden + 1
    before = _before_cache(prefill.cache, model.config.layers_hidden)
    _assert_cache(prefill.cache, expected, "text.before", model.config.layers_hidden)

    keep = model(input_ids=ids, attention_mask=mask, logits_to_keep=1).logits
    _close(keep, expected["text.prefill"][:, -1:], kind="logits")

    next_token = prefill.logits[:, -1].argmax(-1, keepdim=True)
    next_mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
    decoded = model(input_ids=next_token, attention_mask=next_mask, cache=prefill.cache, use_cache=True)
    _close(decoded.logits, expected["text.decode"], kind="logits")
    _assert_cache(decoded.cache, expected, "text.after", model.config.layers_hidden)

    # The cache is mutated in place; retain the expected pre-decode values explicitly.
    for layer in range(model.config.layers_hidden):
        for name, kind in (("K", "keys"), ("V", "values")):
            _close(before[f"{layer}{name}"], expected[f"text.before{layer}{name}"], kind="logits")

    labels = ids.clone()
    labels[0, 0] = -100
    loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
    assert loss is not None and torch.isfinite(loss).all()


@pytest.mark.parametrize("attn_implementation", ["eager", "sdpa"])
@torch.no_grad()
def test_fixture_image_embeddings_vision_forward_cache_and_decode(attn_implementation):
    inputs = _tensors("inputs")
    expected = _tensors("expected")
    ids = inputs["image.input_ids"]
    grid = inputs["image.image_grid_thw"]
    pixels = inputs["image.pixel_values"]
    mask = torch.ones_like(ids)
    model = _load_fixture_model(attn_implementation)

    tower = model.vision_tower(pixels, grid)
    _close(tower.pooler_output, expected["vision"], kind="vision")

    pixels_4d = pixels.reshape(-1, 3, 14, 14)
    tower_4d = model.vision_tower(pixels_4d, grid)
    _close(tower_4d.pooler_output, expected["vision"], kind="vision")

    split = model.get_image_features(pixels, grid)
    assert [part.shape for part in split] == [(2, 32), (1, 32)]
    torch.testing.assert_close(
        torch.cat(split, dim=0), expected["vision"], atol=ATOL["vision"], rtol=ATOL["vision"]
    )

    embeds = model.prepare_inputs_embeds(
        input_ids=ids, pixel_values=pixels, image_grid_thw=grid
    )
    _close(embeds, expected["image.embedding"], kind="vision")

    prefill = model(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grid,
        use_cache=True,
    )
    _close(prefill.logits, expected["image.prefill"], kind="logits")
    _assert_cache(prefill.cache, expected, "image.before", model.config.layers_hidden)

    next_token = prefill.logits[:, -1].argmax(-1, keepdim=True)
    next_mask = torch.cat([mask, torch.ones_like(mask[:, :1])], dim=1)
    decoded = model(input_ids=next_token, attention_mask=next_mask, cache=prefill.cache, use_cache=True)
    _close(decoded.logits, expected["image.decode"], kind="logits")
    _assert_cache(decoded.cache, expected, "image.after", model.config.layers_hidden)


def test_fixture_greedy_generation_cached_and_uncached():
    inputs = _tensors("inputs")
    expected = _tensors("expected")
    model = _load_fixture_model()
    kwargs = _greedy_kwargs()

    text_args = {
        "input_ids": inputs["text.input_ids"],
        "attention_mask": inputs["text.attention_mask"],
    }
    for cached, name in ((True, "text.generateTrue"), (False, "text.generateFalse")):
        generated = model.generate(**text_args, use_cache=cached, **kwargs)
        assert torch.equal(generated, expected[name])

    image_args = {
        "input_ids": inputs["image.input_ids"],
        "attention_mask": torch.ones_like(inputs["image.input_ids"]),
        "pixel_values": inputs["image.pixel_values"],
        "image_grid_thw": inputs["image.image_grid_thw"],
    }
    for cached, name in ((True, "image.generateTrue"), (False, "image.generateFalse")):
        generated = model.generate(**image_args, use_cache=cached, **kwargs)
        assert torch.equal(generated, expected[name])


@pytest.mark.parametrize("use_cache", [True, False])
@torch.no_grad()
def test_beam_generation_preserves_each_samples_packed_images(use_cache):
    model = _load_fixture_model()
    inputs = _tensors("inputs")
    pixels = torch.cat([inputs["image.pixel_values"], inputs["image.pixel_values"][:4].flip(0)])
    # Two different images in the first row, a third image in the last row,
    # and a text-only row between them.
    grid = torch.tensor([[1, 2, 2], [1, 2, 4], [1, 2, 2]])
    ids = torch.tensor([[1, 62, 2, 62, 62, 3], [1, 4, 5, 6, 7, 3], [1, 62, 8, 9, 10, 3]])
    generation = {
        **_greedy_kwargs(),
        "num_beams": 2,
        "use_cache": use_cache,
        "return_dict_in_generate": True,
        "output_logits": True,
    }
    batched = model.generate(
        ids, pixel_values=pixels[:16], image_grid_thw=grid, **generation
    )
    row_inputs = [
        {"pixel_values": pixels[:12], "image_grid_thw": grid[:2]},
        {},
        {"pixel_values": pixels[12:16], "image_grid_thw": grid[2:]},
    ]
    for row, image_args in enumerate(row_inputs):
        single = model.generate(ids[row : row + 1], **image_args, **generation)
        assert torch.equal(batched.sequences[row : row + 1], single.sequences)
        for actual, expected in zip(batched.logits, single.logits, strict=True):
            _close(actual[row * 2 : row * 2 + 2], expected, kind="logits")


@pytest.mark.parametrize("use_cache", [True, False])
@torch.no_grad()
def test_beam_generation_keeps_surplus_image_slots_as_text(use_cache):
    model = _load_fixture_model()
    inputs = _tensors("inputs")
    ids = torch.cat([inputs["image.input_ids"], torch.tensor([[62]])], dim=1)
    images = {
        "pixel_values": inputs["image.pixel_values"],
        "image_grid_thw": inputs["image.image_grid_thw"],
    }
    expected = model(ids, **images, use_cache=False).logits[:, -1]
    result = model.generate(
        ids, **images, **_greedy_kwargs(), num_beams=2, use_cache=use_cache,
        return_dict_in_generate=True, output_logits=True,
    )
    _close(result.logits[0], expected.expand(2, -1), kind="logits")


@pytest.mark.parametrize("num_beams", [1, 2])
@torch.no_grad()
def test_uncached_generated_image_token_does_not_shift_next_row(num_beams):
    model = _load_fixture_model()
    inputs = _tensors("inputs")
    ids = inputs["image.input_ids"]
    images = {
        "pixel_values": inputs["image.pixel_values"],
        "image_grid_thw": inputs["image.image_grid_thw"],
    }
    expected = model(torch.cat([ids, torch.tensor([[62]])], dim=1), **images).logits[:, -1]
    result = model.generate(
        ids.repeat(2, 1), **{key: value.repeat(2, 1) for key, value in images.items()},
        **_greedy_kwargs(), num_beams=num_beams, use_cache=False,
        prefix_allowed_tokens_fn=lambda batch_id, tokens: [62],
        return_dict_in_generate=True, output_logits=True,
    )
    _close(result.logits[1][::num_beams], expected.expand(2, -1), kind="logits")


@torch.no_grad()
def test_multimodal_embedding_rules_and_validation():
    inputs = _tensors("inputs")
    model = _load_fixture_model()
    ids = inputs["image.input_ids"]
    grid = inputs["image.image_grid_thw"]
    pixels = inputs["image.pixel_values"]
    embedding = model.get_input_embeddings()

    extra_slot = torch.cat([ids, torch.tensor([[62]])], dim=1)
    embeds = model.prepare_inputs_embeds(
        input_ids=extra_slot, pixel_values=pixels, image_grid_thw=grid
    )
    torch.testing.assert_close(
        embeds[:, -1], embedding(torch.tensor([[62]])).squeeze(0), atol=0, rtol=0
    )

    insufficient = ids[:, :4]
    with pytest.raises(ValueError, match="image"):
        model.prepare_inputs_embeds(
            input_ids=insufficient, pixel_values=pixels, image_grid_thw=grid
        )

    extra_ok = torch.cat([ids, torch.tensor([[7]])], dim=1)
    embeds = model.prepare_inputs_embeds(
        input_ids=extra_ok, pixel_values=pixels, image_grid_thw=grid
    )
    torch.testing.assert_close(embeds[:, -1], embedding(torch.tensor([[7]])).squeeze(0), atol=0, rtol=0)

    explicit = embedding(ids)
    bypassed = model.prepare_inputs_embeds(
        input_ids=ids, inputs_embeds=explicit, pixel_values=pixels, image_grid_thw=grid
    )
    assert bypassed is explicit

    with pytest.raises(ValueError):
        model.prepare_inputs_embeds(
            input_ids=ids, pixel_values=pixels, image_grid_thw=grid[:0]
        )
    with pytest.raises(ValueError):
        model.prepare_inputs_embeds(
            input_ids=torch.empty((0, 0), dtype=torch.long),
            pixel_values=pixels,
            image_grid_thw=grid,
        )


def test_checkpoint_keys_round_trip_and_sentinel_values():
    source = _tensors("weights")
    model = _load_fixture_model()
    state = model.state_dict()

    sentinel_pairs = {
        "vision_tower.patch_embedding.proj.weight": "vision_tower.patch_embed.patchifier.proj.weight",
        "vision_tower.patch_embedding.proj.bias": "vision_tower.patch_embed.patchifier.proj.bias",
        "vision_tower.patch_embedding.norm.weight": "vision_tower.patch_embed.patchifier.norm.weight",
        "vision_tower.layers.0.self_attn.fused_qkv.weight": "vision_tower.blocks.0.attn.qkv.weight",
        "vision_tower.layers.0.self_attn.out.weight": "vision_tower.blocks.0.attn.proj.weight",
        "vision_tower.layers.0.input_layernorm.weight": "vision_tower.blocks.0.norm1.weight",
        "vision_tower.layers.0.post_attn_layernorm.weight": "vision_tower.blocks.0.norm2.weight",
        "vision_tower.layers.0.mlp.gate.weight": "vision_tower.blocks.0.mlp.fc1.weight",
        "vision_tower.layers.0.mlp.up.weight": "vision_tower.blocks.0.mlp.fc3.weight",
        "vision_tower.layers.0.mlp.down.weight": "vision_tower.blocks.0.mlp.fc2.weight",
        "vision_tower.final_layernorm.weight": "vision_tower.post_trunk_norm.weight",
        "model.token_embedding.weight": "model.embed_tokens.weight",
        "model.layers.0.self_attn.q.weight": "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k.bias": "model.layers.0.self_attn.k_proj.bias",
        "model.layers.0.self_attn.v.weight": "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.out.weight": "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate.weight": "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up.weight": "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down.weight": "model.layers.0.mlp.down_proj.weight",
    }
    for runtime, released in sentinel_pairs.items():
        assert runtime in state, runtime
        assert released in source, released
        torch.testing.assert_close(state[runtime], source[released], atol=0, rtol=0)

    with _artifact_dir("dots-ocr-roundtrip") as path:
        saved = path / "saved"
        model.save(saved)
        saved_weights = load_file(str(saved / "model.safetensors"))
        assert set(saved_weights) == set(state)
        for key, value in state.items():
            assert torch.equal(saved_weights[key], value), key
        reloaded, info = DotsOCRQModel.loader.load(
            saved, attn_implementation="eager", dtype=torch.float32, output_loading_info=True
        )
        assert not any(info.values()), info
        assert set(reloaded.state_dict()) == set(state)
        for key in state:
            assert torch.equal(reloaded.state_dict()[key], state[key]), key


def test_partial_vision_checkpoint_preserves_loaded_conv_weight():
    source = _tensors("weights")
    released_weight = "vision_tower.patch_embed.patchifier.proj.weight"
    released_bias = "vision_tower.patch_embed.patchifier.proj.bias"
    source[released_weight].fill_(0.125)
    del source[released_bias]
    with _artifact_dir("dots-ocr-partial") as path:
        shutil.copy2(FIXTURES / "config.json", path / "config.json")
        safetensors_save_file(source, str(path / "model.safetensors"))
        model, info = DotsOCRQModel.loader.load(
            path, attn_implementation="eager", dtype=torch.float32, output_loading_info=True
        )
    projection = model.vision_tower.patch_embedding.proj
    assert info["missing_keys"] == {"vision_tower.patch_embedding.proj.bias"}
    assert torch.equal(projection.weight, source[released_weight])
    assert torch.count_nonzero(projection.bias) == 0


def test_configured_tied_head_survives_canonical_save_and_reload():
    config = DotsOCRConfig.load(FIXTURES, tie_word_embeddings=True)
    model = DotsOCRForCausalLM(config)
    assert model.lm_head.weight is model.model.token_embedding.weight
    with _artifact_dir("dots-ocr-tied") as path:
        model.save(path)
        saved = load_file(str(path / "model.safetensors"))
        assert "lm_head.weight" not in saved
        assert torch.equal(saved["model.token_embedding.weight"], model.model.token_embedding.weight)
        reloaded = DotsOCRQModel.loader.load(path)
    assert reloaded.lm_head.weight is reloaded.model.token_embedding.weight
    assert torch.equal(reloaded.lm_head.weight, model.lm_head.weight)


@pytest.mark.parametrize("method", ["gptq", "awq_lazy"])
@torch.no_grad()
def test_text_only_quantizes_decoder_projections_and_round_trips(method):
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix="dots-ocr-quant-", dir=ARTIFACTS))
    try:
        shutil.copy2(FIXTURES / "config.json", staged / "config.json")
        shutil.copy2(FIXTURES / "weights.safetensors", staged / "model.safetensors")
        if method == "gptq":
            config = QuantizeConfig(
                bits=4, group_size=16, placement=PlacementConfig(device="cpu"), desc_act=False, sym=True, offload=OffloadConfig(enabled=False)
            )
        else:
            config = AWQConfig(
                bits=4, group_size=16, format=FORMAT.GEMM, placement=PlacementConfig(device="cpu"), fallback=None,
                offload=OffloadConfig(enabled=True, path=str(staged / 'offload')),
            )
        wrapper = GPTQModel.load(
            str(staged),
            quantization=config,
            backend=BACKEND.TORCH,
            dtypes=DtypeConfig(compute=torch.float16),
            attn=EagerAttn(),
            tokenizer=_synthetic_tokenizer(),
        )
        if method == "awq_lazy":
            assert wrapper.checkpoint_source is not None
            assert wrapper.model.vision_tower.patch_embedding.proj.weight.is_meta
        row = {
            "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]),
            "attention_mask": torch.ones((1, 8), dtype=torch.long),
        }
        wrapper.quantize(
            CalibrationConfig(dataset=[row, row], batch_size=1, min_length=1),
            backend=BACKEND.TORCH,
        )

        expected = {
            f"model.layers.{layer}.{leaf}"
            for layer in range(2)
            for leaf in (
                "self_attn.q",
                "self_attn.k",
                "self_attn.v",
                "self_attn.out",
                "mlp.gate",
                "mlp.up",
                "mlp.down",
            )
        }
        packed = {
            name
            for name, module in wrapper.model.named_modules()
            if isinstance(module, BaseQuantLinear)
        }
        assert packed == expected
        for name in (
            "model.token_embedding",
            "model.norm",
            "model.layers.0.input_layernorm",
            "model.layers.0.post_attn_layernorm",
            "vision_tower.patch_embedding.proj",
            "vision_tower.layers.0.self_attn.fused_qkv",
            "vision_tower.merger.ln_q",
            "lm_head",
        ):
            module = wrapper.model.get_submodule(name)
            assert not isinstance(module, BaseQuantLinear), name

        saved = staged / "quantized"
        wrapper.save(str(saved))
        saved_keys = {
            key
            for shard in saved.glob("*.safetensors")
            for key in load_file(str(shard))
        }
        assert {key.removesuffix(".qweight") for key in saved_keys if key.endswith(".qweight")} == expected
        reference = _tensors("weights")["vision_tower.patch_embed.patchifier.proj.weight"].half()
        for shard in saved.glob("*.safetensors"):
            payload = load_file(str(shard))
            if "vision_tower.patch_embedding.proj.weight" in payload:
                assert torch.equal(payload["vision_tower.patch_embedding.proj.weight"], reference)
                break
        else:
            pytest.fail("Missing canonical vision projection in the packed checkpoint")
        assert list(saved.glob("*.safetensors"))
        assert not list(saved.glob("*.bin"))
        loaded = GPTQModel.load(
            str(saved),
            backend=BACKEND.TORCH,
            placement=PlacementConfig(device="cpu"),
            dtypes=DtypeConfig(compute=torch.float16),
            attn=EagerAttn(),
            tokenizer=_synthetic_tokenizer(),
        )
        loaded_packed = {
            name
            for name, module in loaded.model.named_modules()
            if isinstance(module, BaseQuantLinear)
        }
        assert loaded_packed == expected
        ids = torch.tensor([[1, 2, 3, 4]])
        logits = loaded.model(
            input_ids=ids,
            attention_mask=torch.ones((1, 4), dtype=torch.long),
            use_cache=False,
        ).logits
        assert torch.isfinite(logits).all()
        generated = loaded.model.generate(
            ids,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=0,
            eos_token_id=None,
        )
        assert generated.shape == (1, 5)
        image = _tensors("inputs")
        image_logits = loaded.model(
            input_ids=image["image.input_ids"],
            pixel_values=image["image.pixel_values"],
            image_grid_thw=image["image.image_grid_thw"],
            use_cache=False,
        ).logits
        assert image_logits.shape == (*image["image.input_ids"].shape, loaded.model.config.vocab)
        assert torch.isfinite(image_logits).all()
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def test_loader_and_forward_without_transformers():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix="dots-ocr-standalone-", dir=ARTIFACTS))
    try:
        shutil.copy2(FIXTURES / "config.json", staged / "config.json")
        shutil.copy2(FIXTURES / "weights.safetensors", staged / "model.safetensors")
        blocker = """
import importlib.abc
import sys

class _BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, _BlockTransformers())
"""
        program = textwrap.dedent(
            """
            import sys
            import torch
            from gptqmodel.models.definitions.dots_ocr import DotsOCRQModel
            from gptqmodel.models.ports.dots_ocr import DotsOCRForCausalLM

            model, info = DotsOCRQModel.loader.load(
                sys.argv[1],
                attn_implementation="eager",
                dtype=torch.float32,
                output_loading_info=True,
            )
            assert not any(info.values()), info
            assert type(model) is DotsOCRForCausalLM
            ids = torch.tensor([[0, 3, 5, 7]])
            mask = torch.ones_like(ids)
            with torch.no_grad():
                logits = model(input_ids=ids, attention_mask=mask).logits
            assert logits.shape == (1, 4, 64)
            assert torch.isfinite(logits).all()
            assert not any(
                name == "transformers" or name.startswith("transformers.")
                for name in sys.modules
            )
            print("DOTS_WITHOUT_TRANSFORMERS_OK")
            """
        )
        repo = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(repo), env.get("PYTHONPATH")])
        )
        result = subprocess.run(
            [sys.executable, "-c", blocker + program, str(staged)],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert result.returncode == 0 and "DOTS_WITHOUT_TRANSFORMERS_OK" in result.stdout, (
            f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\n"
            f"stderr:\n{result.stderr[-4000:]}"
        )
    finally:
        shutil.rmtree(staged, ignore_errors=True)


def test_processor_matches_fixture_and_chat_template_semantics():
    inputs = _tensors("inputs")
    expected = _tensors("expected")
    image_processor = DotsImageProcessor()
    image_out = image_processor(inputs["rgb"], return_tensors="pt")
    assert image_out["image_grid_thw"].tolist() == [[1, 4, 6]]
    _close(image_out["pixel_values"], expected["processor.pixel_values"], kind="processor")

    processor = DotsVLProcessor(image_processor, _synthetic_tokenizer())
    assert processor.image_token == "<|imgpad|>"
    assert processor.image_token_id == 151665

    out = processor(
        text="A<|imgpad|>B",
        images=[inputs["rgb"]],
        return_tensors="pt",
    )
    assert out["input_ids"].tolist() == expected["processor.input_ids"].tolist()
    assert out["attention_mask"].tolist() == expected["processor.attention_mask"].tolist()
    assert out["image_grid_thw"].tolist() == expected["processor.image_grid_thw"].tolist()
    _close(out["pixel_values"], expected["processor.pixel_values"], kind="processor")

    one_image = {
        "role": "user",
        "content": [
            {"type": "image", "image": "unused"},
            {"type": "text", "text": "OCR"},
        ],
    }
    rendered = processor.apply_chat_template(
        [one_image], add_generation_prompt=True, tokenize=False
    )
    assert rendered == " <|img|><|imgpad|><|endofimg|>OCR<|assistant|>"

    rendered = processor.apply_chat_template(
        [{"role": "user", "content": "hello"}],
        add_generation_prompt=True,
        tokenize=False,
    )
    assert rendered == "<|user|>hello<|endofuser|><|assistant|>"

    rendered = processor.apply_chat_template(
        [{"role": "system", "content": "rules"}, {"role": "user", "content": "hi"}],
        add_generation_prompt=True,
        tokenize=False,
    )
    assert rendered == (
        "<|system|>rules<|endofsystem|>\n"
        "<|user|>hi<|endofuser|><|assistant|>"
    )

    rendered = processor.apply_chat_template(
        [
            {"role": "user", "content": "one"},
            {"role": "assistant", "content": "two"},
            {"role": "user", "content": "three"},
        ],
        add_generation_prompt=True,
        tokenize=False,
    )
    assert rendered == (
        "<|user|>one<|endofuser|><|assistant|>two<|endofassistant|>"
        "<|user|>three<|endofuser|><|assistant|>"
    )


def test_processor_tokenizer_and_image_processor_validation():
    with pytest.raises(ValueError):
        DotsOCRConfig(vision_config={"spatial_merge_size": 3})
    with pytest.raises(ValueError, match="aspect"):
        DotsImageProcessor()(torch.zeros((4, 1024, 3), dtype=torch.uint8))

    processor = DotsVLProcessor(DotsImageProcessor(), _synthetic_tokenizer())
    with pytest.raises(ValueError):
        processor(text="<|imgpad|>", images=None)


def test_local_qwen2_tokenizer_wrapper_loads_synthetic_bpe():
    with _artifact_dir("dots-ocr-tokenizer") as path:
        alphabet = list("abcdefghijklmnopqrstuvwxyz")
        backend = Tokenizer(models.BPE(unk_token="<|endoftext|>"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        backend.train_from_iterator(
            ["abcdefghijklmnopqrstuvwxyz"],
            trainer=trainers.BpeTrainer(
                vocab_size=64,
                special_tokens=["<|endoftext|>", "<|imgpad|>"],
                initial_alphabet=alphabet,
            ),
        )
        backend.save(str(path / "tokenizer.json"))
        (path / "tokenizer_config.json").write_text(
            json.dumps(
                {
                    "tokenizer_class": "Qwen2Tokenizer",
                    "eos_token": "<|endoftext|>",
                    "unk_token": "<|endoftext|>",
                    "additional_special_tokens": ["<|imgpad|>"],
                    "chat_template": "{{ messages }}",
                }
            )
        )
        tokenizer = DotsOCRTokenizer.load(
            path, trust_remote_code=True, code_revision="ignored"
        )
        assert tokenizer.eos_token == "<|endoftext|>"
        assert tokenizer.convert_tokens_to_ids("<|imgpad|>") > 0
        assert tokenizer("abc").input_ids


def test_public_load_exposes_dots_processor():
    with _artifact_dir("dots-ocr-processor") as path:
        shutil.copy2(FIXTURES / "config.json", path / "config.json")
        shutil.copy2(FIXTURES / "weights.safetensors", path / "model.safetensors")
        (path / "preprocessor_config.json").write_text(json.dumps({
            "image_processor_type": "Qwen2VLImageProcessor",
            "processor_class": "DotsVLProcessor",
            "min_pixels": 3136,
            "max_pixels": 6272,
            "temporal_patch_size": 1,
        }))
        loaded = GPTQModel.load(str(path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), tokenizer=_synthetic_tokenizer())

    assert isinstance(loaded.processor, DotsVLProcessor)
    inputs = loaded.processor(text="A<|imgpad|>B", images=[_tensors("inputs")["rgb"]], return_tensors="pt")
    assert inputs["image_grid_thw"].tolist() == [[1, 4, 6]]
    assert loaded.processor.image_processor.size["longest_edge"] == 6272


def test_hostile_auto_map_is_ignored_for_loader_and_public_load(monkeypatch):
    with _artifact_dir("dots-ocr-hostile") as path:
        target = path / "ckpt"
        shutil.copytree(FIXTURES, target)
        (target / "weights.safetensors").rename(target / "model.safetensors")
        config = json.loads((target / "config.json").read_text())
        config["auto_map"] = {
            "AutoConfig": "evil.EvilConfig",
            "AutoModel": "evil.EvilModel",
            "AutoModelForCausalLM": "evil.EvilForCausalLM",
        }
        (target / "config.json").write_text(json.dumps(config))
        marker = path / "ran"
        (target / "evil.py").write_text(
            f"open({str(marker)!r}, 'w').write('ran')\nclass EvilConfig: pass\n"
        )
        monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", "1")
        monkeypatch.setattr(
            "transformers.dynamic_module_utils.get_class_from_dynamic_module",
            lambda *_args, **_kwargs: pytest.fail("checkpoint Python was imported"),
        )
        model, info = DotsOCRQModel.loader.load(
            target, attn_implementation="eager", dtype=torch.float32, output_loading_info=True
        )
        assert not any(info.values()), info
        assert type(model) is DotsOCRForCausalLM
        assert type(model.config) is DotsOCRConfig

        loaded = GPTQModel.load(
            str(target),
            remote=RemoteCodeConfig(model=True, tokenizer=True),
            placement=PlacementConfig(device="cpu"),
            dtypes=DtypeConfig(compute=torch.float32),
            tokenizer=_synthetic_tokenizer(),
        )
        assert type(loaded.model) is DotsOCRForCausalLM
        assert loaded.trust_remote_code is False
        assert not marker.exists()
