# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Black-box checks for the PaddleOCR-VL clean-room port and fixtures."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, RemoteCodeConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.paddleocr_vl import PaddleOCRVLQModel
from gptqmodel.models.ports.paddleocr_vl.checkpoint import (
    checkpoint_key_for_load,
    released_checkpoint_key,
)
from gptqmodel.models.ports.paddleocr_vl.configuration_paddleocr_vl import (
    PaddleOCRVisionConfig,
    PaddleOCRVLConfig,
)
from gptqmodel.models.ports.paddleocr_vl.image_processing_paddleocr_vl import PaddleOCRVLImageProcessor
from gptqmodel.models.ports.paddleocr_vl.modeling_paddleocr_vl import PaddleOCRVLForConditionalGeneration
from gptqmodel.models.ports.runtime import DynamicCache
from tests.tiny_tokenizer import write_tiny_tokenizer


FIXTURES = Path(__file__).parent / "fixtures" / "cleanroom" / "paddleocr_vl"
ATOL = 2e-6
RTOL = 1e-5
PIXEL_ATOL = 3e-7
RELEASED_INVENTORY_SHA256 = "78794bff6dc590f03a3d3044ce740449e1eccf40a783df136a23157422788953"


def _close(actual, reference, *, atol=ATOL, rtol=RTOL):
    torch.testing.assert_close(
        actual.detach().float(),
        reference.float(),
        atol=atol,
        rtol=rtol,
    )


def _fixture_config_dict():
    raw = json.loads((FIXTURES / "config.json").read_text())
    raw.pop("attn_implementation", None)
    raw["vision_config"] = dict(raw["vision_config"])
    raw["vision_config"].pop("attn_implementation", None)
    return raw


def _reference_weights(weights):
    mapped = {}
    for released, tensor in weights.items():
        if released.startswith(("model.embed_tokens", "model.layers", "model.norm")):
            runtime = "model.language_model." + released[len("model.") :]
        elif released.startswith("visual."):
            runtime = "model.visual." + released[len("visual.") :]
        elif released.startswith("mlp_AR."):
            runtime = "model.projector." + released[len("mlp_AR.") :]
        else:
            runtime = released
        if "vision_model.head." in runtime or "packing_position_embedding" in runtime:
            continue
        mapped[runtime] = tensor
    return mapped


def _reference_and_local(weights, dtype, backend, raw=None):
    from transformers import (
        PaddleOCRVLConfig as ReferenceConfig,
    )
    from transformers import (
        PaddleOCRVLForConditionalGeneration as ReferenceModel,
    )

    if raw is None:
        raw = _fixture_config_dict()
    reference = ReferenceModel(ReferenceConfig(**raw, attn_implementation=backend)).eval()
    reference.load_state_dict(
        {key: tensor.to(dtype) for key, tensor in _reference_weights(weights).items()},
        assign=True,
        strict=True,
    )
    local = PaddleOCRVLForConditionalGeneration(
        PaddleOCRVLConfig(**raw, attn_implementation=backend)
    ).eval()
    local.load_state_dict(
        {checkpoint_key_for_load(key): tensor.to(dtype) for key, tensor in weights.items()},
        assign=True,
        strict=True,
    )
    return reference, local


def _stage_checkpoint(path: Path, weights: dict[str, torch.Tensor] | None = None, config=None):
    path.mkdir(parents=True, exist_ok=True)
    shutil.copy(FIXTURES / "config.json", path / "config.json")
    if config is not None:
        (path / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if weights is None:
        shutil.copy(FIXTURES / "weights.safetensors", path / "model.safetensors")
    else:
        save_file(weights, str(path / "model.safetensors"))
    return path


def _load(path: Path):
    return PaddleOCRVLQModel.loader.load(
        path,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()


@pytest.fixture(scope="module")
def fixture_tensors():
    return {
        "inputs": load_file(str(FIXTURES / "inputs.safetensors")),
        "outputs": load_file(str(FIXTURES / "outputs.safetensors")),
        "weights": load_file(str(FIXTURES / "weights.safetensors")),
    }


@pytest.fixture(scope="module")
def fixture_model(tmp_path_factory):
    path = _stage_checkpoint(tmp_path_factory.mktemp("paddleocr_vl_fixture"))
    return _load(path)


def test_definition_and_config_contract():
    assert MODEL_MAP["paddleocr_vl"] is PaddleOCRVLQModel
    assert PaddleOCRVLQModel.fusable is None
    assert PaddleOCRVLQModel.require_trust_remote_code is False
    assert PaddleOCRVLQModel.loader.config_class.endswith(".configuration_paddleocr_vl.PaddleOCRVLConfig")
    assert PaddleOCRVLQModel.loader.model_class.endswith(".modeling_paddleocr_vl.PaddleOCRVLForConditionalGeneration")
    assert PaddleOCRVLQModel.loader.processor_class.endswith(".processing_paddleocr_vl.PaddleOCRVLProcessor")

    raw = json.loads((FIXTURES / "config.json").read_text())
    config = PaddleOCRVLConfig(**raw)
    assert isinstance(config.vision_config, PaddleOCRVisionConfig)
    assert config.rope_parameters["rope_theta"] == 500000.0
    assert config.rope_parameters["mrope_section"] == [2, 3, 3]
    assert config.vision_config.temporal_patch_size == 2
    assert config.vision_config.tokens_per_second == 2

    release = PaddleOCRVLConfig(dtype="bfloat16", torch_dtype="bfloat16")
    assert release.dtype == torch.bfloat16
    assert (release.hidden_size, release.intermediate_size, release.num_hidden_layers) == (1024, 3072, 18)
    assert (release.num_attention_heads, release.num_key_value_heads, release.head_dim) == (16, 2, 128)
    assert release.vocab_size == 103424
    assert release.max_position_embeddings == 131072
    assert (release.image_token_id, release.video_token_id) == (100295, 101307)
    assert (release.vision_start_token_id, release.vision_end_token_id) == (101305, 101306)
    assert (release.pad_token_id, release.bos_token_id, release.eos_token_id) == (0, 1, 2)
    assert release.use_cache is False and release.tie_word_embeddings is False and release.use_bias is False
    assert release.rope_parameters["mrope_section"] == [16, 24, 24]
    assert (release.vision_config.hidden_size, release.vision_config.intermediate_size) == (1152, 4304)
    assert release.vision_config.num_hidden_layers == 27 and release.vision_config.image_size == 384
    assert release.vision_config.spatial_merge_size == 2

    with pytest.raises(ValueError, match="mrope_section"):
        PaddleOCRVLConfig(rope_scaling={"mrope_section": [1, 1, 1]})
    with pytest.raises(ValueError, match="sliding window"):
        PaddleOCRVLConfig(sliding_window=4)
    with pytest.raises(ValueError, match="compression_ratio"):
        PaddleOCRVLConfig(compression_ratio=2.0)
    with pytest.raises(ValueError, match="dropout"):
        PaddleOCRVLConfig(hidden_dropout_prob=0.1)
    with pytest.raises(ValueError, match="temporal"):
        PaddleOCRVisionConfig(temporal_patch_size=0)

    custom = PaddleOCRVLConfig(
        head_dim=16,
        rope_theta=1234.0,
        rope_scaling={"mrope_section": [2, 2, 4]},
    )
    assert custom.rope_parameters["rope_theta"] == 1234.0
    assert custom.rope_parameters["mrope_section"] == [2, 2, 4]


def test_released_inventory_digest_and_runtime_canonical_names():
    config = PaddleOCRVLConfig()
    with torch.device("meta"):
        model = PaddleOCRVLForConditionalGeneration(config)
    state = model.state_dict()
    assert len(state) == 620
    released = {
        released_checkpoint_key(name): list(tensor.shape)
        for name, tensor in state.items()
    }
    assert len(released) == 620
    digest = hashlib.sha256(
        json.dumps(released, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert digest == RELEASED_INVENTORY_SHA256
    assert released["visual.vision_model.head.probe"] == [1, 1, 1152]
    assert released["visual.vision_model.head.attention.in_proj_weight"] == [3456, 1152]
    assert released["visual.vision_model.embeddings.position_embedding.weight"] == [729, 1152]
    assert released["visual.vision_model.embeddings.packing_position_embedding.weight"] == [32768, 1152]
    assert released["mlp_AR.linear_1.weight"] == [4608, 4608]
    assert released["mlp_AR.linear_2.weight"] == [1024, 4608]

    assert "model.token_embedding.weight" in state
    assert "model.layers.0.self_attn.q.weight" in state
    assert "model.layers.0.self_attn.out.weight" in state
    assert "model.layers.0.mlp.gate.weight" in state
    assert "visual.vision_model.final_layernorm.weight" in state
    assert "visual.vision_model.encoder.layers.0.self_attn.q.weight" in state
    assert "visual.vision_model.head.self_attn.fused_qkv.weight" in state
    assert "visual.vision_model.head.mlp.up.weight" in state
    assert model.model.layers[0].self_attn.q.node_path == ".text.layer.0.self_attn.q"
    assert model.visual.vision_model.encoder.layers[0].self_attn.q.node_path == ".vision.layer.0.self_attn.q"
    replacement = torch.nn.Embedding(config.vocab, config.hidden_size, device="meta")
    model.set_input_embeddings(replacement)
    assert replacement.node_name == "token_embedding"
    assert replacement.node_path == ".text.token_embedding"


def test_strict_load_grouped_ingress_sentinels_and_roundtrip(tmp_path, fixture_tensors):
    canonical = _stage_checkpoint(tmp_path / "canonical")
    model = _load(canonical)
    state = model.state_dict()
    weights = fixture_tensors["weights"]
    for released, tensor in weights.items():
        runtime = checkpoint_key_for_load(released)
        assert runtime in state
        assert torch.equal(state[runtime], tensor), released
        assert released_checkpoint_key(runtime) == released

    grouped = {}
    for released, tensor in weights.items():
        if released.startswith("visual."):
            key = "model.visual." + released[len("visual.") :]
        elif released.startswith("mlp_AR."):
            key = "model.projector." + released[len("mlp_AR.") :]
        elif released.startswith("model."):
            key = "model.language_model." + released[len("model.") :]
        else:
            key = released
        grouped[key] = tensor
    sentinel = torch.arange(weights["lm_head.weight"].numel(), dtype=torch.float32).reshape_as(
        weights["lm_head.weight"]
    ) / 1000.0
    grouped["lm_head.weight"] = sentinel
    grouped_dir = _stage_checkpoint(tmp_path / "grouped", grouped)
    grouped_model = _load(grouped_dir)
    assert torch.equal(grouped_model.lm_head.weight, sentinel)
    assert torch.equal(grouped_model.model.token_embedding.weight, weights["model.embed_tokens.weight"])
    assert torch.equal(grouped_model.visual.vision_model.head.probe, weights["visual.vision_model.head.probe"])
    assert torch.equal(grouped_model.modality_projector.linear_2.weight, weights["mlp_AR.linear_2.weight"])

    assert checkpoint_key_for_load("model.layers.0.self_attn.q_extra.weight") == (
        "model.layers.0.self_attn.q_extra.weight"
    )
    assert checkpoint_key_for_load("visual.vision_model.encoder.layers.0.self_attn.q_extra.weight") == (
        "visual.vision_model.encoder.layers.0.self_attn.q_extra.weight"
    )

    saved = tmp_path / "saved"
    model.save(saved)
    saved_weights = load_file(str(saved / "model.safetensors"))
    assert set(saved_weights) == set(state)
    assert "modality_projector.linear_2.weight" in saved_weights
    assert "model.layers.0.self_attn.q.weight" in saved_weights
    for name, tensor in state.items():
        assert torch.equal(saved_weights[name], tensor), name
    reloaded = _load(saved)
    for name, tensor in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[name], tensor), name


def test_image_processor_fixture_and_validation(fixture_tensors):
    rgb = fixture_tensors["inputs"]["rgb"]
    outputs = fixture_tensors["outputs"]
    image = torch.from_numpy(rgb.numpy()) if hasattr(rgb, "numpy") else rgb
    processor = PaddleOCRVLImageProcessor(patch_size=14, merge_size=2)
    result = processor(image, return_tensors="pt")
    assert result["image_grid_thw"].tolist() == outputs["image_grid_thw"].tolist() == [[1, 18, 34]]
    _close(result["pixel_values"], outputs["pixel_values"], atol=PIXEL_ATOL, rtol=0.0)
    assert result["pixel_values"].shape == (612, 3, 14, 14)

    odd = torch.zeros((70, 70, 3), dtype=torch.uint8)
    with pytest.raises(ValueError, match="divisible by merge_size"):
        processor(odd, return_tensors="pt", do_resize=False)
    with pytest.raises(ValueError, match="aspect ratio"):
        processor(torch.zeros((20, 5000, 3), dtype=torch.uint8), return_tensors="pt")
    with pytest.raises(ValueError):
        processor(object())


@torch.no_grad()
def test_projected_images_and_perturbation_isolation(fixture_model, fixture_tensors):
    inputs = fixture_tensors["inputs"]
    outputs = fixture_tensors["outputs"]
    pixels = inputs["packed.pixel_values"]
    grids = inputs["packed.image_grid_thw"]
    projected = fixture_model.get_image_features(pixels, grids)
    assert projected.shape == (6, 32)
    _close(projected, outputs["projected"])

    altered = pixels.clone()
    altered[:16] = altered[:16] + 0.25
    altered_projected = fixture_model.get_image_features(altered, grids)
    assert not torch.allclose(altered_projected[:4], projected[:4])
    _close(altered_projected[4:], projected[4:])

    with pytest.raises(ValueError, match="pixel_values"):
        fixture_model.visual(pixels, torch.tensor([[1, 2, 4]]))
    with pytest.raises(ValueError, match="divisible"):
        fixture_model.visual(pixels, torch.tensor([[1, 3, 8]]))


@torch.inference_mode()
def test_packed_cached_and_full_fixture_replay(fixture_model, fixture_tensors):
    inputs = fixture_tensors["inputs"]
    outputs = fixture_tensors["outputs"]
    ids = inputs["packed.input_ids"]
    mask = inputs["packed.attention_mask"]
    pixels = inputs["packed.pixel_values"]
    grids = inputs["packed.image_grid_thw"]
    tokens = outputs["packed.cached.tokens"]

    out = fixture_model(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        use_cache=True,
    )
    assert torch.equal(out.positions, outputs["packed.positions"])
    assert torch.equal(out.delta, outputs["packed.delta"])
    assert out.cache is out.cache
    assert isinstance(out.cache, DynamicCache)
    _close(out.logits, outputs["packed.cached0.logits"])
    cache = out.cache
    for index in range(fixture_model.config.num_hidden_layers):
        layer = cache.layers[index]
        _close(layer.keys, outputs[f"packed.cached0.k{index}"])
        _close(layer.values, outputs[f"packed.cached0.v{index}"])

    for step in (1, 2):
        next_ids = tokens[:, 12 + step : 13 + step]
        mask = torch.ones((1, 13 + step), dtype=mask.dtype)
        out = fixture_model(
            input_ids=next_ids,
            attention_mask=mask,
            cache=cache,
            use_cache=True,
        )
        assert out.cache is cache
        _close(out.logits, outputs[f"packed.cached{step}.logits"])
        for index in range(fixture_model.config.num_hidden_layers):
            layer = cache.layers[index]
            _close(layer.keys, outputs[f"packed.cached{step}.k{index}"])
            _close(layer.values, outputs[f"packed.cached{step}.v{index}"])

    for step, length in enumerate((13, 14, 15)):
        prefix = tokens[:, :length]
        out = fixture_model(
            input_ids=prefix,
            attention_mask=torch.ones((1, length), dtype=mask.dtype),
            pixel_values=pixels,
            image_grid_thw=grids,
            use_cache=False,
        )
        _close(out.logits, outputs[f"packed.full{step}.logits"])


@torch.inference_mode()
def test_text_batch_cached_and_full_fixture_replay(fixture_model, fixture_tensors):
    inputs = fixture_tensors["inputs"]
    outputs = fixture_tensors["outputs"]
    ids = inputs["text.input_ids"]
    mask = inputs["text.attention_mask"]
    tokens = outputs["text.cached.tokens"]

    out = fixture_model(input_ids=ids, attention_mask=mask, use_cache=True)
    assert torch.equal(out.positions, outputs["text.positions"])
    assert torch.equal(out.delta, outputs["text.delta"])
    _close(out.logits, outputs["text.cached0.logits"])
    cache = out.cache
    for index in range(fixture_model.config.num_hidden_layers):
        layer = cache.layers[index]
        _close(layer.keys, outputs[f"text.cached0.k{index}"])
        _close(layer.values, outputs[f"text.cached0.v{index}"])

    for step in (1, 2):
        next_ids = tokens[:, 3 + step : 4 + step]
        ids = torch.cat([ids, next_ids], dim=1)
        mask = torch.cat([mask, torch.ones((2, 1), dtype=mask.dtype)], dim=1)
        out = fixture_model(input_ids=next_ids, attention_mask=mask, cache=cache, use_cache=True)
        _close(out.logits, outputs[f"text.cached{step}.logits"])
        for index in range(fixture_model.config.num_hidden_layers):
            layer = cache.layers[index]
            _close(layer.keys, outputs[f"text.cached{step}.k{index}"])
            _close(layer.values, outputs[f"text.cached{step}.v{index}"])

    for step, length in enumerate((4, 5, 6)):
        out = fixture_model(
            input_ids=tokens[:, :length],
            attention_mask=torch.cat([mask[:, :4], torch.ones((2, length - 4), dtype=mask.dtype)], dim=1),
            use_cache=False,
        )
        _close(out.logits, outputs[f"text.full{step}.logits"])


@torch.inference_mode()
def test_generation_cached_and_full(fixture_model, fixture_tensors):
    inputs = fixture_tensors["inputs"]
    outputs = fixture_tensors["outputs"]
    for cache in (True, False):
        packed = fixture_model.generate(
            input_ids=inputs["packed.input_ids"],
            attention_mask=inputs["packed.attention_mask"],
            pixel_values=inputs["packed.pixel_values"],
            image_grid_thw=inputs["packed.image_grid_thw"],
            max_new_tokens=3,
            do_sample=False,
            use_cache=cache,
            return_dict_in_generate=True,
            output_logits=True,
        )
        assert torch.equal(packed.sequences, outputs["packed.cached.generate" if cache else "packed.full.generate"])
        for step, logits in enumerate(packed.logits):
            mode = "cached" if cache else "full"
            _close(logits, outputs[f"packed.{mode}{step}.logits"][:, -1])
        text = fixture_model.generate(
            input_ids=inputs["text.input_ids"],
            attention_mask=inputs["text.attention_mask"],
            max_new_tokens=3,
            do_sample=False,
            use_cache=cache,
        )
        assert torch.equal(text, outputs["text.cached.generate" if cache else "text.full.generate"])


@torch.inference_mode()
def test_beam_generation_with_packed_images(fixture_model, fixture_tensors):
    inputs = fixture_tensors["inputs"]
    kwargs = {
        key: inputs[f"packed.{key}"]
        for key in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
    }
    dense = fixture_model(**kwargs, use_cache=False).logits[:, -1]
    generated = fixture_model.generate(
        **kwargs, num_beams=2, max_new_tokens=2, use_cache=True,
        return_dict_in_generate=True, output_logits=True,
    )
    _close(generated.logits[0], dense.expand(2, -1))


@torch.inference_mode()
def test_static_cache_generation_matches_fixture(fixture_model, fixture_tensors):
    inputs = fixture_tensors["inputs"]
    kwargs = {
        key: inputs[f"packed.{key}"]
        for key in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
    }
    generated = fixture_model.generate(
        **kwargs, max_new_tokens=3, use_cache=True, cache_implementation="static",
        disable_compile=True, return_dict_in_generate=True, output_logits=True,
    )
    for step, logits in enumerate(generated.logits):
        _close(logits, fixture_tensors["outputs"][f"packed.cached{step}.logits"][:, -1])


@torch.inference_mode()
def test_cached_continuation_after_single_left_padded_token(fixture_model):
    prefill = fixture_model(
        input_ids=torch.tensor([[0, 0, 5]]), attention_mask=torch.tensor([[0, 0, 1]]), use_cache=True,
    )
    continuation = fixture_model(
        input_ids=torch.tensor([[6]]), attention_mask=torch.tensor([[0, 0, 1, 1]]), cache=prefill.cache,
    )
    dense = fixture_model(input_ids=torch.tensor([[5, 6]]))
    assert continuation.positions.flatten().tolist() == [1, 1, 1]
    _close(continuation.logits[:, -1], dense.logits[:, -1])


@torch.inference_mode()
def test_inputs_embeds_without_attention_mask(fixture_model, fixture_tensors):
    ids = fixture_tensors["inputs"]["text.input_ids"]
    dense = fixture_model(ids, use_cache=False)
    embeds = fixture_model.get_input_embeddings()(ids)
    embedded = fixture_model(inputs_embeds=embeds, use_cache=False)
    _close(embedded.logits, dense.logits)


@torch.inference_mode()
def test_masks_labels_outputs_and_logits_to_keep(fixture_model, fixture_tensors):
    inputs = fixture_tensors["inputs"]
    ids = inputs["packed.input_ids"]
    mask = inputs["packed.attention_mask"]
    pixels = inputs["packed.pixel_values"]
    grids = inputs["packed.image_grid_thw"]

    base = fixture_model(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        use_cache=False,
    )
    sequence = ids.shape[1]
    causal = torch.arange(sequence)[None, :] <= torch.arange(sequence)[:, None]
    valid = mask.to(dtype=torch.bool)
    allowed = valid[:, None, None, :] & causal[None, None, :, :]
    bool_out = fixture_model(
        input_ids=ids,
        attention_mask=allowed,
        pixel_values=pixels,
        image_grid_thw=grids,
        use_cache=False,
    )
    _close(bool_out.logits, base.logits)
    additive = torch.zeros(allowed.shape, dtype=torch.float32).masked_fill(~allowed, float("-inf"))
    additive_out = fixture_model(
        input_ids=ids,
        attention_mask=additive,
        pixel_values=pixels,
        image_grid_thw=grids,
        use_cache=False,
    )
    _close(additive_out.logits, base.logits)

    labels = ids.clone()
    labels[0, 0] = -100
    labelled = fixture_model(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        labels=labels,
        use_cache=False,
    )
    expected_loss = torch.nn.functional.cross_entropy(
        base.logits[:, :-1].float().reshape(-1, base.logits.shape[-1]),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    _close(labelled.loss, expected_loss, atol=1e-7, rtol=1e-6)

    kept = fixture_model(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        logits_to_keep=2,
        use_cache=False,
    )
    assert kept.logits.shape == (1, 2, 64)
    _close(kept.logits, base.logits[:, -2:])

    detailed = fixture_model(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        output_hidden_states=True,
        output_attentions=True,
        use_cache=False,
    )
    assert len(detailed.hidden_states) == fixture_model.config.num_hidden_layers + 1
    assert len(detailed.attentions) == fixture_model.config.num_hidden_layers
    assert detailed.attentions[0].shape == (1, 4, 13, 13)
    _close(detailed.attentions[0].sum(dim=-1), torch.ones((1, 4, 13)))


@torch.inference_mode()
def test_validation_errors_and_image_replacement(fixture_model, fixture_tensors):
    inputs = fixture_tensors["inputs"]
    ids = inputs["packed.input_ids"]
    pixels = inputs["packed.pixel_values"]
    grids = inputs["packed.image_grid_thw"]

    with pytest.raises(ValueError, match="placeholder"):
        fixture_model(input_ids=ids)
    with pytest.raises(ValueError, match="image_grid_thw"):
        fixture_model(input_ids=ids, pixel_values=pixels)
    with pytest.raises(ValueError, match="image placeholder count"):
        fixture_model(
            input_ids=torch.cat([ids[:, :2], ids[:, 3:]], dim=1),
            pixel_values=pixels,
            image_grid_thw=grids,
        )
    with pytest.raises(ValueError, match="patches"):
        fixture_model(input_ids=ids, pixel_values=pixels, image_grid_thw=grids[:1])
    with pytest.raises(ValueError, match="Cache"):
        fixture_model(input_ids=ids, pixel_values=pixels, image_grid_thw=grids, cache=())
    with pytest.raises(ValueError, match="three entries"):
        fixture_model(
            input_ids=ids,
            attention_mask=torch.ones((1, ids.shape[1]), dtype=torch.long),
            pixel_values=pixels,
            image_grid_thw=grids[:, :2],
        )


@torch.inference_mode()
def test_embedding_replacement_and_explicit_inputs_embeds(fixture_model, fixture_tensors):
    inputs = fixture_tensors["inputs"]
    ids = inputs["packed.input_ids"]
    mask = inputs["packed.attention_mask"]
    pixels = inputs["packed.pixel_values"]
    grids = inputs["packed.image_grid_thw"]

    output = fixture_model(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        output_hidden_states=True,
        use_cache=False,
    )
    projected = fixture_model.get_image_features(pixels, grids)
    expected = fixture_model.model.token_embedding(ids)
    image_mask = ids == fixture_model.config.image_token_id
    expected[image_mask] = projected.to(dtype=expected.dtype)
    _close(output.hidden_states[0], expected, atol=1e-7, rtol=0)

    explicit = fixture_model(
        inputs_embeds=expected,
        attention_mask=mask,
        position_ids=output.positions,
        use_cache=False,
    )
    _close(explicit.logits, output.logits, atol=1e-7, rtol=0)


@pytest.mark.parametrize("trust", [False, True])
def test_hostile_auto_map_is_ignored(tmp_path, monkeypatch, trust):
    target = _stage_checkpoint(tmp_path / "ckpt")
    config = json.loads((target / "config.json").read_text())
    config["auto_map"] = {
        "AutoConfig": "hostile.HostileConfig",
        "AutoModel": "hostile.HostileModel",
        "AutoProcessor": "hostile.HostileProcessor",
    }
    (target / "config.json").write_text(json.dumps(config))
    marker = tmp_path / "executed"
    (target / "hostile.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\nclass Hostile: pass\n"
    )
    write_tiny_tokenizer(target, vocab_size=64)
    loaded = GPTQModel.load(str(target), remote=RemoteCodeConfig(model=trust, tokenizer=trust), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    assert type(loaded.model) is PaddleOCRVLForConditionalGeneration
    assert type(loaded.model.config) is PaddleOCRVLConfig
    assert not marker.exists()


@pytest.mark.cpu
def test_tiny_awq_quantize_save_reload(tmp_path):
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization.config import AWQConfig, CalibrationConfig

    target = _stage_checkpoint(tmp_path / "ckpt")
    write_tiny_tokenizer(target, vocab_size=64)
    dense = PaddleOCRVLQModel.loader.load(
        target,
        dtype=torch.float16,
        attn_implementation="eager",
    ).eval()
    kept = {
        name: tensor.clone()
        for name, tensor in dense.state_dict().items()
        if not name.startswith("model.layers.")
    }
    inputs = load_file(str(FIXTURES / "inputs.safetensors"))
    calibration = [
        {
            "input_ids": inputs["packed.input_ids"],
            "attention_mask": inputs["packed.attention_mask"],
            "pixel_values": inputs["packed.pixel_values"],
            "image_grid_thw": inputs["packed.image_grid_thw"],
        }
    ]
    model = GPTQModel.load(
        str(target),
        quantization=AWQConfig(placement=PlacementConfig(device="cpu"), group_size=16, offload=OffloadConfig(enabled=False)),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        remote=RemoteCodeConfig(model=False, tokenizer=False),
    )
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    quantized = [
        name for name, module in model.model.named_modules() if isinstance(module, AwqTorchLinear)
    ]
    assert len(quantized) == 14 and all(name.startswith("model.layers.") for name in quantized)
    state = model.model.state_dict()
    for name, tensor in kept.items():
        assert torch.equal(state[name].cpu(), tensor), name
    out = tmp_path / "quantized"
    model.save(str(out))
    keys = load_file(str(out / "model.safetensors"))
    assert "model.layers.0.self_attn.q.qweight" in keys
    assert "modality_projector.linear_2.weight" in keys
    reloaded = GPTQModel.load(str(out), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    reloaded_quantized = [
        name for name, module in reloaded.model.named_modules() if isinstance(module, AwqTorchLinear)
    ]
    assert sorted(reloaded_quantized) == sorted(quantized)
    with torch.inference_mode():
        logits = reloaded.model(input_ids=torch.tensor([[1, 5, 9, 11]])).logits
    assert torch.isfinite(logits).all()


@pytest.mark.cpu
def test_tiny_gptq_quantize_save_reload(tmp_path):
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.quantization.config import CalibrationConfig, GPTQConfig

    target = _stage_checkpoint(tmp_path / "ckpt")
    write_tiny_tokenizer(target, vocab_size=64)
    dense = PaddleOCRVLQModel.loader.load(
        target,
        dtype=torch.float16,
        attn_implementation="eager",
    ).eval()
    kept = {
        name: tensor.clone()
        for name, tensor in dense.state_dict().items()
        if not name.startswith("model.layers.")
    }
    inputs = load_file(str(FIXTURES / "inputs.safetensors"))
    calibration = [
        {
            "input_ids": inputs["packed.input_ids"],
            "attention_mask": inputs["packed.attention_mask"],
            "pixel_values": inputs["packed.pixel_values"],
            "image_grid_thw": inputs["packed.image_grid_thw"],
        }
    ]
    model = GPTQModel.load(
        str(target),
        quantization=GPTQConfig(placement=PlacementConfig(device="cpu"), group_size=16, offload=OffloadConfig(enabled=False)),
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.float16),
        remote=RemoteCodeConfig(model=False, tokenizer=False),
    )
    model.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    quantized = [
        name for name, module in model.model.named_modules() if isinstance(module, TorchLinear)
    ]
    assert len(quantized) == 14 and all(name.startswith("model.layers.") for name in quantized)
    state = model.model.state_dict()
    for name, tensor in kept.items():
        assert torch.equal(state[name].cpu(), tensor), name
    out = tmp_path / "quantized"
    model.save(str(out))
    keys = load_file(str(out / "model.safetensors"))
    assert "model.layers.0.self_attn.q.qweight" in keys
    assert "modality_projector.linear_2.weight" in keys
    reloaded = GPTQModel.load(str(out), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"))
    reloaded_quantized = [
        name for name, module in reloaded.model.named_modules() if isinstance(module, TorchLinear)
    ]
    assert sorted(reloaded_quantized) == sorted(quantized)
    with torch.inference_mode():
        logits = reloaded.model(input_ids=torch.tensor([[1, 5, 9, 11]])).logits
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_attention_backends_match_reference(fixture_tensors, backend, dtype):
    weights = fixture_tensors["weights"]
    reference, local = _reference_and_local(weights, dtype, backend)
    inputs = fixture_tensors["inputs"]
    ids = inputs["packed.input_ids"]
    mask = inputs["packed.attention_mask"]
    pixels = inputs["packed.pixel_values"]
    grids = inputs["packed.image_grid_thw"]
    image_token_id = json.loads((FIXTURES / "config.json").read_text())["image_token_id"]

    reference_logits = reference(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        mm_token_type_ids=(ids == image_token_id).long(),
        use_cache=False,
    ).logits
    local_logits = local(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        use_cache=False,
    ).logits
    reference_image = torch.cat(reference.get_image_features(pixels, grids).pooler_output, dim=0)
    local_image = local.get_image_features(pixels, grids)
    tolerance = ATOL if dtype == torch.float32 else 1e-4
    _close(local_logits, reference_logits, atol=tolerance, rtol=tolerance)
    _close(local_image, reference_image, atol=tolerance, rtol=tolerance)


@torch.inference_mode()
def test_eager_output_attentions_match_reference(fixture_tensors):
    weights = fixture_tensors["weights"]
    reference, local = _reference_and_local(weights, torch.float32, "eager")
    inputs = fixture_tensors["inputs"]
    ids = inputs["packed.input_ids"]
    mask = inputs["packed.attention_mask"]
    pixels = inputs["packed.pixel_values"]
    grids = inputs["packed.image_grid_thw"]
    image_token_id = json.loads((FIXTURES / "config.json").read_text())["image_token_id"]

    reference_out = reference(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        mm_token_type_ids=(ids == image_token_id).long(),
        use_cache=False,
        output_attentions=True,
    )
    local_out = local(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        use_cache=False,
        output_attentions=True,
    )
    assert len(local_out.attentions) == len(reference_out.attentions) == 2
    for local_weights, reference_weights in zip(local_out.attentions, reference_out.attentions):
        assert local_weights.shape == reference_weights.shape
        assert local_weights.dtype == reference_weights.dtype
        _close(local_weights, reference_weights)
        _close(local_weights.sum(dim=-1), torch.ones_like(local_weights[..., 0]))


@torch.inference_mode()
def test_sdpa_output_attentions_match_reference(fixture_tensors):
    weights = fixture_tensors["weights"]
    reference, local = _reference_and_local(weights, torch.float32, "sdpa")
    inputs = fixture_tensors["inputs"]
    ids = inputs["packed.input_ids"]
    mask = inputs["packed.attention_mask"]
    pixels = inputs["packed.pixel_values"]
    grids = inputs["packed.image_grid_thw"]
    image_token_id = json.loads((FIXTURES / "config.json").read_text())["image_token_id"]

    reference_out = reference(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        mm_token_type_ids=(ids == image_token_id).long(),
        use_cache=False,
        output_attentions=True,
    )
    local_out = local(
        input_ids=ids,
        attention_mask=mask,
        pixel_values=pixels,
        image_grid_thw=grids,
        use_cache=False,
        output_attentions=True,
    )
    assert reference_out.attentions == ()
    assert local_out.attentions == ()


def test_sdpa_configuration_reaches_vision(tmp_path):
    raw = json.loads((FIXTURES / "config.json").read_text())
    raw.pop("attn_implementation", None)
    assert raw["vision_config"]["attn_implementation"] == "eager"
    config = PaddleOCRVLConfig(**raw, attn_implementation="sdpa")
    assert config._attn_implementation == "sdpa"
    assert config.vision_config._attn_implementation == "sdpa"

    model = PaddleOCRVLForConditionalGeneration(config)
    assert model.get_attn_implementation() == {"": "sdpa", "vision_config": "sdpa"}
    model.set_attn_implementation("eager")
    assert model.get_attn_implementation() == {"": "eager", "vision_config": "eager"}

    path = _stage_checkpoint(tmp_path / "sdpa")
    loaded = PaddleOCRVLQModel.loader.load(
        path,
        dtype=torch.float32,
        attn_implementation="sdpa",
    ).eval()
    assert loaded.config._attn_implementation == "sdpa"
    assert loaded.config.vision_config._attn_implementation == "sdpa"
    assert loaded.visual.vision_model.config._attn_implementation == "sdpa"


@torch.inference_mode()
def test_additive_attention_mask_matches_reference(fixture_tensors):
    weights = fixture_tensors["weights"]
    reference, local = _reference_and_local(weights, torch.float16, "eager")
    ids = fixture_tensors["inputs"]["text.input_ids"]
    additive = torch.zeros(2, 1, 4, 4, dtype=torch.float32)
    additive[..., 0] = 70000.0
    reference_logits = reference(input_ids=ids, attention_mask=additive, use_cache=False).logits
    local_logits = local(input_ids=ids, attention_mask=additive, use_cache=False).logits
    _close(local_logits, reference_logits, atol=1e-4, rtol=1e-4)


@torch.inference_mode()
def test_vision_activation_matches_reference(fixture_tensors):
    weights = fixture_tensors["weights"]
    raw = _fixture_config_dict()
    raw["vision_config"]["hidden_act"] = "gelu"
    reference, local = _reference_and_local(weights, torch.float32, "eager", raw=raw)
    pixels = fixture_tensors["inputs"]["packed.pixel_values"]
    grids = fixture_tensors["inputs"]["packed.image_grid_thw"]
    reference_image = torch.cat(reference.get_image_features(pixels, grids).pooler_output, dim=0)
    _close(local.get_image_features(pixels, grids), reference_image)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mask_kind", ["bool", "additive"])
def test_tiled_eager_attention_matches_dense(monkeypatch, dtype, mask_kind):
    import gptqmodel_torch.attention as attention_module
    from gptqmodel_torch.attention import eager_gqa, tiled_eager_gqa

    torch.manual_seed(7)
    batch, heads, kv_heads, queries, keys, dim = 2, 4, 2, 9, 7, 8
    query = torch.randn(batch, heads, queries, dim, dtype=dtype, requires_grad=True)
    key = torch.randn(batch, kv_heads, keys, dim, dtype=dtype, requires_grad=True)
    value = torch.randn(batch, kv_heads, keys, dim, dtype=dtype, requires_grad=True)
    allowed = torch.ones(batch, 1, queries, keys, dtype=torch.bool).tril()
    if mask_kind == "bool":
        mask = allowed
    else:
        mask = torch.where(
            allowed,
            torch.zeros((), dtype=dtype),
            torch.full((), torch.finfo(dtype).min, dtype=dtype),
        )

    dense, dense_weights = eager_gqa(query, key, value, mask, 0.5, 2, 0.0, False)
    monkeypatch.setattr(attention_module, "_ATTN_SCORE_ELEMENTS", 2)
    tiled, tiled_weights = tiled_eager_gqa(
        query,
        key,
        value,
        mask,
        0.5,
        2,
        0.0,
        False,
        output_attentions=True,
    )
    tolerance = 1e-5 if dtype == torch.float32 else 1e-4
    _close(tiled, dense, atol=tolerance, rtol=tolerance)
    _close(tiled_weights, dense_weights, atol=tolerance, rtol=tolerance)
    if dtype == torch.float32:
        dense_loss = dense.sum() + dense_weights.sum()
        tiled_loss = tiled.sum() + tiled_weights.sum()
        dense_grads = torch.autograd.grad(dense_loss, (query, key, value))
        tiled_grads = torch.autograd.grad(tiled_loss, (query, key, value))
        for tiled_grad, dense_grad in zip(tiled_grads, dense_grads):
            torch.testing.assert_close(tiled_grad, dense_grad, atol=1e-5, rtol=1e-4)


def test_tiled_eager_attention_skips_weights_when_not_requested(monkeypatch):
    import gptqmodel_torch.attention as attention_module
    from gptqmodel_torch.attention import tiled_eager_gqa

    monkeypatch.setattr(attention_module, "_ATTN_SCORE_ELEMENTS", 2)
    query = torch.randn(1, 2, 5, 4)
    key = torch.randn(1, 1, 5, 4)
    value = torch.randn(1, 1, 5, 4)
    context, weights = tiled_eager_gqa(query, key, value, None, 0.5, 2, 0.0, False)
    assert context.shape == (1, 5, 2, 4)
    assert weights is None
