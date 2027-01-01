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
from gptqmodel.models.definitions.altclip import AltCLIPQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.altclip.checkpoint import checkpoint_key
from gptqmodel.models.ports.altclip.configuration import AltCLIPConfig
from gptqmodel.models.ports.altclip.modeling import AltCLIPModel
from gptqmodel.models.ports.native.auto import NativeConfig, NativeProcessor
from gptqmodel.weight_loader import safe_open


_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
_ENCODER = "vision_model.encoder.layers"


def _options():
    shared = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 64}
    return {
        "attn_implementation": "eager",
        "text_config": dict(**shared, vocab_size=8, max_position_embeddings=16, project_dim=24),
        "vision_config": dict(**shared, image_size=48, patch_size=16),
        "projection_dim": 16,
    }


def test_altclip_released_plan():
    # BAAI/AltCLIP at 17788d7d45af0e41d0f10682fe91d655ac96435c
    config = AltCLIPConfig.load(Path(__file__).parents[1] / "fixtures/ports/altclip")
    with torch.device("meta"):
        model = AltCLIPModel(config)
    plan = ModulePlan.from_tree(AltCLIPQModel.module_tree)
    state = model.state_dict()
    assert len(state) == 787
    # Translated release header, excluding both regenerated position index buffers.
    shapes = {k: list(v.shape) for k, v in state.items()}
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "3eb5a89d2ee27ce8380a1882e44e71cd44f600017c796f757d2ffa8dababb145"
    for layer in model.vision_model.encoder.layers:
        owners = {name.rpartition(".")[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}
        assert AltCLIPQModel.awq_fold_declarations(None, layer) == []
    assert plan.find("self_attn.q_extra") is None

    assert checkpoint_key("text_model.roberta.encoder.layer.0.attention.output.dense.weight") == (
        "text_model.roberta.encoder.layers.0.attention.output.out.weight"
    )
    assert checkpoint_key("text_model.roberta.encoder.layer.0.output.dense.weight") == (
        "text_model.roberta.encoder.layers.0.output.down.weight"
    )


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_altclip_packed_reload(tmp_path, recipe):
    source = tmp_path / "nested/altclip"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        dense = AltCLIPModel(AltCLIPConfig(**_options())).eval().bfloat16()
    state = dense.state_dict()
    state[f"{_ENCODER}.0.self_attn.q_proj.weight"] = state.pop(f"{_ENCODER}.0.self_attn.q.weight")
    state["text_model.roberta.encoder.layer.0.attention.self.query.weight"] = state.pop(
        "text_model.roberta.encoder.layers.0.attention.self.q.weight"
    )
    state["text_model.roberta.embeddings.word_embeddings.weight"] = state.pop("text_model.roberta.embeddings.token_embedding.weight")
    dense.save(source, state_dict=state)
    from tokenicer.compat.tokenization.legacy_xlm_roberta import XLMRobertaTokenizer

    vocab = [(word, -1.0) for word in ("<s>", "<pad>", "</s>", "<unk>", "▁", "春", "节", "狗")]
    XLMRobertaTokenizer(vocab=vocab).save(source)
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 48}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(
        tmp_path, quantization=quant, hub=HubConfig(subfolder="nested/altclip", offline=True), **options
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
    selected = NativeConfig.load(tmp_path, subfolder="nested/altclip", local_files_only=True)
    assert isinstance(selected, AltCLIPConfig)
    processor = NativeProcessor.load(tmp_path, subfolder="nested/altclip", local_files_only=True)
    torch.testing.assert_close(processor(images[-1]).pixel_values, pixels, atol=0, rtol=0)
    with torch.inference_mode():
        inputs = dict(packed.processor(images=images[-1], text=["春节", "狗"]))
        assert inputs["input_ids"].tolist() == [[0, 4, 5, 6, 2], [0, 4, 7, 2, 1]]
        inputs["pixel_values"] = pixels.bfloat16()
        result = packed.model(**inputs)
        logits = result.logits_per_image
        assert logits.shape == (1, 2) and logits.isfinite().all()
        torch.testing.assert_close(logits.T, result.logits_per_text)
        torch.testing.assert_close(logits, working.model(**inputs).logits_per_image, atol=0, rtol=0)
        torch.testing.assert_close(result.text_embeds, dense(**inputs).text_embeds)


def test_altclip_bidirectional_reference():
    oracle = pytest.importorskip("transformers")
    reference = oracle.AltCLIPModel(oracle.AltCLIPConfig(**_options())).eval()
    native = AltCLIPModel(AltCLIPConfig(**_options())).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    inputs = {
        "input_ids": torch.tensor([[0, 4, 5, 6, 2], [0, 4, 7, 2, 1]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
        "pixel_values": torch.randn(1, 3, 48, 48),
    }
    with torch.inference_mode():
        text_inputs = {k: v for k, v in inputs.items() if k != "pixel_values"}
        text_ref = reference.text_model(**text_inputs)
        text_actual = native.text_model(**text_inputs)
        for key in ("pooler_output", "last_hidden_state"):
            torch.testing.assert_close(getattr(text_actual, key), getattr(text_ref, key), atol=1e-5, rtol=1e-5)
        expected = reference(**inputs)
        result = native(**inputs)
        for field in ("text_embeds", "image_embeds", "logits_per_image", "logits_per_text"):
            torch.testing.assert_close(result[field], expected[field], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_altclip_vision_only(tmp_path, recipe):
    from gptqmodel.models.ports.altclip.configuration import AltCLIPVisionConfig
    from gptqmodel.models.ports.altclip.modeling import AltCLIPVisionModel

    config = AltCLIPVisionConfig(attn_implementation="eager", **_options()["vision_config"])
    model = AltCLIPVisionModel(config).eval().bfloat16()
    source = tmp_path / "vision"
    state = model.state_dict()
    state[f"{_ENCODER}.0.self_attn.q_proj.weight"] = state.pop(f"{_ENCODER}.0.self_attn.q.weight")
    if recipe is AWQConfig:
        state = {name.removeprefix("vision_model."): weight for name, weight in state.items()}
    model.save(source, state_dict=state)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16),
               "hub": HubConfig(offline=True)}
    cpu = PlacementConfig(device="cpu")
    assert isinstance(NativeConfig.load(source, local_files_only=True), AltCLIPVisionConfig)
    processor = NativeProcessor.load(source, local_files_only=True)
    assert processor(torch.zeros(3, 32, 48, dtype=torch.uint8)).pixel_values.shape == (1, 3, 48, 48)
    images = torch.randn(5, 3, 48, 48, generator=torch.Generator().manual_seed(45)).bfloat16()
    dense = GPTQModel.load(source, placement=cpu, **options)
    torch.testing.assert_close(dense.model.state_dict(), model.state_dict(), atol=0, rtol=0)
    with torch.inference_mode():
        reference = model(pixel_values=images)
        actual = dense.model(pixel_values=images)
        torch.testing.assert_close(actual.last_hidden_state, reference.last_hidden_state)
        torch.testing.assert_close(actual.pooler_output, reference.pooler_output)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    working = GPTQModel.load(source, quantization=quant, **options)
    rows = [{"pixel_values": image.unsqueeze(0)} for image in images[:4]]
    if recipe is GPTQConfig:
        rows = [{"pixel_values": torch.cat((image, image[:, :16]), dim=1).unsqueeze(0),
                 "interpolate_pos_encoding": torch.tensor([True])} for image in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == {
            f"{_ENCODER}.{i}.{name}" for i in range(2) for name in _PROJECTIONS
        }
    packed = GPTQModel.load(target, placement=cpu, **options)
    assert packed.tokenizer is None
    with torch.inference_mode():
        result = packed.model(pixel_values=images[-1:])
        assert result.last_hidden_state.shape == (1, 10, 32)
        assert torch.isfinite(result.last_hidden_state).all()
        torch.testing.assert_close(result.pooler_output, packed.model.vision_model.final_layernorm(result.last_hidden_state[:, 0]))


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_altclip_text_only(tmp_path, recipe):
    from gptqmodel.models.ports.altclip.configuration import AltCLIPTextConfig
    from gptqmodel.models.ports.altclip.modeling import AltCLIPTextModel
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear

    params = _options()["text_config"]
    config = AltCLIPTextConfig(attn_implementation="eager", **params)
    model = AltCLIPTextModel(config).eval().bfloat16()
    source = tmp_path / "text"
    state = model.state_dict()
    state["roberta.encoder.layer.0.attention.self.query.weight"] = state.pop("roberta.encoder.layers.0.attention.self.q.weight")
    if recipe is GPTQConfig:
        state = {"text_model." + name: value for name, value in state.items()}
    model.save(source, state_dict=state)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16),
               "hub": HubConfig(offline=True)}
    cpu = PlacementConfig(device="cpu")
    inputs = {
        "input_ids": torch.tensor([[0, 4, 5, 6, 2], [0, 4, 7, 2, 1]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]),
    }
    dense = GPTQModel.load(source, placement=cpu, **options)
    torch.testing.assert_close(dense.model.state_dict(), model.state_dict(), rtol=0, atol=0)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    working = GPTQModel.load(source, quantization=quant, **options)
    rows = [{k: v[i:i + 1] for k, v in inputs.items()} for i in range(2)]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    packed = GPTQModel.load(target, placement=cpu, **options)
    assert packed.tokenizer is None
    assert {name for name, m in packed.model.named_modules() if isinstance(m, BaseQuantLinear)} == {
        f"roberta.encoder.layers.{layer}.{name}" for layer in range(2)
        for name in ("attention.self.q", "attention.self.k", "attention.self.v", "attention.output.out", "intermediate.up", "output.down")
    }
    with torch.inference_mode():
        actual = packed.model(**inputs)
        assert actual.last_hidden_state.shape == (2, 5, 24)
        torch.testing.assert_close(actual["pooler_output"], actual.last_hidden_state[:, 0])
        torch.testing.assert_close(actual.last_hidden_state, working.model(**inputs).last_hidden_state, rtol=0, atol=0)
