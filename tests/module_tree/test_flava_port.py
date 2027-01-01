# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.flava import FlavaQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.flava.checkpoint import checkpoint_key
from gptqmodel.models.ports.flava.configuration import FlavaConfig
from gptqmodel.models.ports.flava.modeling import FlavaModel
from gptqmodel.models.ports.native.auto import NativeConfig, NativeProcessor
from gptqmodel.weight_loader import safe_open


_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
_ENCODER = "image_model.encoder.layers"


def _options():
    shared = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 64}
    return {
        "attn_implementation": "eager",
        "text_config": dict(**shared, vocab_size=8, max_position_embeddings=16),
        "image_config": dict(**shared, image_size=48, patch_size=16),
        "projection_dim": 16,
        "multimodal_config": dict(**shared),
    }


def test_flava_released_plan():
    config = FlavaConfig.load(Path(__file__).parents[1] / "fixtures/ports/flava")
    with torch.device("meta"):
        model = FlavaModel(config)
    plan = ModulePlan.from_tree(FlavaQModel.module_tree)
    state = model.state_dict()
    assert len(state) == 507
    # Translated release header, including dense fusion weights.
    shapes = {k: list(v.shape) for k, v in state.items()}
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "9e2619a3997879e235735a424442ee4f47b51f035e406eb9dc2a1da1474499cd"
    for layer in model.image_model.encoder.layers:
        owners = {name.rpartition(".")[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}
        assert FlavaQModel.awq_fold_declarations(None, layer) == []
    assert plan.find("self_attn.q_extra") is None

@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_flava_packed_reload(tmp_path, recipe):
    source = tmp_path / "nested/flava"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        dense = FlavaModel(FlavaConfig(**_options())).eval().bfloat16()
    state = dense.state_dict()
    state["flava.image_model.encoder.layer.0.attention.attention.query.weight"] = state.pop(
        f"{_ENCODER}.0.self_attn.q.weight"
    )
    state["flava.text_model.embeddings.word_embeddings.weight"] = state.pop("text_model.embeddings.token_embedding.weight")
    dense.save(source, state_dict=state)
    (source / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n春\n节\n狗\n", encoding="utf-8")
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 48}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(
        tmp_path, quantization=quant, hub=HubConfig(subfolder="nested/flava", offline=True), **options
    )
    images = torch.randint(0, 256, (5, 3, 39, 51), generator=torch.Generator().manual_seed(45), dtype=torch.uint8)
    rows = [dict(working.processor(image, return_tensors="pt")) for image in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    paths = {f"{_ENCODER}.{i}.{name}" for i in range(2) for name in _PROJECTIONS}
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.rpartition(".")[0] not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(target, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is not None
    pixels = packed.processor(images[-1], return_tensors="pt").pixel_values
    assert pixels.shape == (1, 3, 48, 48)
    selected = NativeConfig.load(tmp_path, subfolder="nested/flava", local_files_only=True)
    assert isinstance(selected, FlavaConfig)
    processor = NativeProcessor.load(tmp_path, subfolder="nested/flava", local_files_only=True)
    torch.testing.assert_close(processor(images[-1]).pixel_values, pixels, atol=0, rtol=0)
    with torch.inference_mode():
        inputs = dict(packed.processor(images=images[-1], text=["春节", "狗"]))
        assert inputs["input_ids"].tolist() == [[2, 5, 6, 3], [2, 7, 3, 0]]
        inputs["pixel_values"] = pixels.bfloat16()
        result = packed.model(**inputs)
        logits = result.logits_per_image
        assert logits.shape == (1, 2) and logits.isfinite().all()
        torch.testing.assert_close(logits.T, result.logits_per_text)
        torch.testing.assert_close(logits, working.model(**inputs).logits_per_image, atol=0, rtol=0)
        torch.testing.assert_close(result.text_embeds, dense(**inputs).text_embeds)
        inputs["pixel_values"] = pixels.bfloat16().expand(2, -1, -1, -1)
        reloaded = packed.model(**inputs, use_multimodal_encoder=True)
        live = working.model(**inputs, use_multimodal_encoder=True)
        assert reloaded.multimodal_embeddings.shape == (2, 15, 32)
        assert reloaded.multimodal_embeddings.isfinite().all()
        torch.testing.assert_close(reloaded.multimodal_embeddings, live.multimodal_embeddings, atol=0, rtol=0)
        torch.testing.assert_close(
            reloaded.multimodal_output.pooler_output, live.multimodal_output.pooler_output, atol=0, rtol=0,
        )


def test_flava_bidirectional_reference():
    oracle = pytest.importorskip("transformers")
    options = _options()
    options["multimodal_config"]["use_cls_token"] = True
    reference = oracle.FlavaModel(oracle.FlavaConfig(**options)).eval()
    native = FlavaModel(FlavaConfig(**_options())).eval()
    mapped = {checkpoint_key(k): v for k, v in reference.state_dict().items()}
    native.load_state_dict({k: mapped[k] for k in native.state_dict()}, strict=True)
    ids = torch.tensor([[2, 5, 6, 3], [2, 7, 3, 0]])
    mask = ids.ne(0).long()
    pixels = torch.randn(1, 3, 48, 48)
    with torch.inference_mode():
        image = reference.image_model(pixels).last_hidden_state[:, 0]
        text = reference.text_model(ids, attention_mask=mask).last_hidden_state[:, 0]
        result = native(pixel_values=pixels, input_ids=ids, attention_mask=mask)
        torch.testing.assert_close(result.image_embeds, torch.nn.functional.normalize(reference.image_projection(image)))
        torch.testing.assert_close(result.text_embeds, torch.nn.functional.normalize(reference.text_projection(text)))
        pixels = torch.cat((pixels, pixels.flip(-1)))
        paired = {"pixel_values": pixels, "input_ids": ids, "attention_mask": mask}
        expected = reference(**paired)
        fused = native(**paired, use_multimodal_encoder=True)
        torch.testing.assert_close(fused.multimodal_embeddings, expected.multimodal_embeddings)
        torch.testing.assert_close(fused.multimodal_output.pooler_output, expected.multimodal_output.pooler_output)
        torch.testing.assert_close(fused.logits_per_image, native(**paired).logits_per_image)


def test_flava_legacy_paired_export_rejects_fusion():
    legacy = FlavaConfig.from_dict(dict(_options(), quantization_config={"bits": 4}))
    model = FlavaModel(legacy).eval()
    assert not any("multimodal_model" in name for name in model.state_dict())
    with torch.inference_mode():
        pixels = torch.randn(1, 3, 48, 48)
        ids = torch.tensor([[2, 7, 3]])
        assert model(pixels, ids).logits_per_image.shape == (1, 1)
        with pytest.raises(ValueError, match="paired-only"):
            model(pixels, ids, use_multimodal_encoder=True)


def test_flava_fusion_requires_paired_batches():
    model = FlavaModel(FlavaConfig(**_options())).eval()
    pixels = torch.randn(1, 3, 48, 48)
    ids = torch.tensor([[2, 5, 3], [2, 6, 3]])
    with torch.inference_mode():
        assert model(pixels, ids).logits_per_image.shape == (1, 2)
        with pytest.raises(ValueError, match="one caption per image"):
            model(pixels, ids, use_multimodal_encoder=True)


def test_flava_defaults_to_eager_and_rejects_sdpa():
    options = _options()
    options.pop("attn_implementation")
    model = FlavaModel(FlavaConfig(**options))
    assert model.config.resolved_attn == "eager"
    assert model.config.image_config.resolved_attn == "eager"
    assert model.config.text_config.resolved_attn == "eager"
    assert model.config.multimodal_config.resolved_attn == "eager"
    with pytest.raises(ValueError, match="does not support"):
        FlavaModel(FlavaConfig(**options, attn_implementation="sdpa"))


def test_flava_training_dropout_matches_reference():
    oracle = pytest.importorskip("transformers")
    options = _options()
    options.pop("attn_implementation")
    local_options = {**options, "image_config": options["image_config"].copy(),
                     "text_config": options["text_config"].copy()}
    for config in (local_options["image_config"], local_options["text_config"]):
        config.update(hidden_dropout_prob=0.5, attention_dropout=0.5)
    reference_options = {**options, "image_config": options["image_config"].copy(),
                         "text_config": options["text_config"].copy()}
    for config in (reference_options["image_config"], reference_options["text_config"]):
        config.update(hidden_dropout_prob=0.5, attention_probs_dropout_prob=0.5)
    reference_options["multimodal_config"] = reference_options["image_config"].copy()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        reference = oracle.FlavaModel(oracle.FlavaConfig(**reference_options)).eval()
        native = FlavaModel(FlavaConfig(**local_options)).eval()
    mapped = {checkpoint_key(name): value for name, value in reference.state_dict().items()}
    native.load_state_dict({name: mapped[name] for name in native.state_dict()}, strict=True)
    reference.train()
    native.train()
    ids = torch.tensor([[2, 5, 6, 3], [2, 7, 3, 0]])
    mask = ids.ne(0).long()
    pixels = torch.randn(1, 3, 48, 48, generator=torch.Generator().manual_seed(4))
    torch.manual_seed(55)
    expected_image = reference.image_model(pixels).last_hidden_state
    torch.manual_seed(55)
    actual_image = native.image_model(pixels)
    torch.manual_seed(55)
    expected_text = reference.text_model(ids, attention_mask=mask).last_hidden_state
    torch.manual_seed(55)
    actual_text = native.text_model(ids, mask, None)
    torch.testing.assert_close(actual_image, expected_image, atol=0, rtol=0)
    torch.testing.assert_close(actual_text, expected_text, atol=0, rtol=0)


def test_flava_image_tokens_are_initialized():
    for seed in (417, 481):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            embedder = FlavaModel(FlavaConfig(**_options())).image_model.embedder
        for weight in (embedder.class_embedding, embedder.position_embedding):
            assert 0.005 < weight.std().item() < 0.06


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_flava_image_only(tmp_path, recipe):
    from gptqmodel.models.ports.flava.configuration import FlavaImageConfig
    from gptqmodel.models.ports.flava.image import FlavaImageModel

    source = tmp_path / "image"
    config = FlavaImageConfig(**_options()["image_config"], attn_implementation="eager")
    model = FlavaImageModel(config).eval().bfloat16()
    state = model.state_dict()
    state["embeddings.mask_token"] = state.pop("embedder.mask_embedding")
    state["encoder.layer.0.attention.attention.query.weight"] = state.pop("encoder.layers.0.self_attn.q.weight")
    model.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 48}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16),
                   "hub": HubConfig(offline=True)}
    cpu = PlacementConfig(device="cpu")
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    working = GPTQModel.load(source, quantization=quant, **options)
    images = torch.randn(5, 3, 48, 48, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(31))
    rows = [{"pixel_values": image[None]} for image in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    loaded = GPTQModel.load(target, placement=cpu, **options)
    assert loaded.tokenizer is None
    paths = {f"encoder.layers.{i}.{name}" for i in range(2) for name in _PROJECTIONS}
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in model.state_dict().items():
            if key.rpartition(".")[0] not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    with torch.inference_mode():
        args = {"pixel_values": images[-1:], "bool_masked_pos": torch.eye(1, 9, dtype=torch.bool)}
        expected = working.model(**args)
        actual = loaded.model(**args)
    assert actual.last_hidden_state.shape == (1, 10, 32)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, rtol=0, atol=0)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output, rtol=0, atol=0)
