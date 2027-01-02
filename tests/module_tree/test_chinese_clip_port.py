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
from gptqmodel.models.definitions.chinese_clip import ChineseCLIPQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.chinese_clip.checkpoint import checkpoint_key
from gptqmodel.models.ports.chinese_clip.configuration import ChineseCLIPConfig
from gptqmodel.models.ports.chinese_clip.modeling import ChineseCLIPModel
from gptqmodel.models.ports.native.auto import NativeConfig, NativeProcessor
from gptqmodel.weight_loader import safe_open


_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
_ENCODER = "vision_model.encoder.layers"


def _options():
    shared = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 64}
    return {
        "attn_implementation": "eager",
        "text_config": dict(**shared, vocab_size=8, max_position_embeddings=16),
        "vision_config": dict(**shared, image_size=48, patch_size=16),
        "projection_dim": 16,
    }


def test_chinese_clip_released_plan():
    # OFA-Sys/chinese-clip-vit-base-patch16 at f2a455dcf33a4efd2db7c1e02f7f431a70a4b0cd
    config = ChineseCLIPConfig.load(Path(__file__).parents[1] / "fixtures/ports/chinese_clip")
    with torch.device("meta"):
        model = ChineseCLIPModel(config)
    plan = ModulePlan.from_tree(ChineseCLIPQModel.module_tree)
    state = model.state_dict()
    assert len(state) == 399
    # Translated release header, excluding both regenerated position index buffers.
    shapes = {k: list(v.shape) for k, v in state.items()}
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest()
    assert digest == "d83dcf56cc4918640a0dafef50328d32f9df3733b246ee4c999b0e2143f4b3e7"
    for layer in model.vision_model.encoder.layers:
        owners = {name.rpartition(".")[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}
        assert ChineseCLIPQModel.awq_fold_declarations(None, layer) == []
    assert plan.find("self_attn.q_extra") is None

    assert checkpoint_key("text_model.encoder.layer.0.attention.output.dense.weight") == (
        "text_model.encoder.layer.0.attention.output.out.weight"
    )
    assert checkpoint_key("text_model.encoder.layer.0.output.dense.weight") == (
        "text_model.encoder.layer.0.output.down.weight"
    )


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_chinese_clip_packed_reload(tmp_path, recipe):
    source = tmp_path / "nested/chinese_clip"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(123)
        dense = ChineseCLIPModel(ChineseCLIPConfig(**_options())).eval().bfloat16()
    state = dense.state_dict()
    state[f"{_ENCODER}.0.self_attn.q_proj.weight"] = state.pop(f"{_ENCODER}.0.self_attn.q.weight")
    state["text_model.embeddings.word_embeddings.weight"] = state.pop("text_model.embeddings.token_embedding.weight")
    dense.save(source, state_dict=state)
    (source / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n春\n节\n狗\n", encoding="utf-8")
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 48}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(
        tmp_path, quantization=quant, hub=HubConfig(subfolder="nested/chinese_clip", offline=True), **options
    )
    images = torch.randint(0, 256, (5, 3, 39, 51), generator=torch.Generator().manual_seed(45), dtype=torch.uint8)
    rows = [dict(working.processor(image, return_tensors="pt")) for image in images[:4]]
    if recipe is GPTQConfig:
        for row in rows:
            pixels = row["pixel_values"]
            row["pixel_values"] = torch.cat((pixels, pixels[:, :, :16]), dim=2)
            row["interpolate_pos_encoding"] = torch.tensor([True])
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
    selected = NativeConfig.load(tmp_path, subfolder="nested/chinese_clip", local_files_only=True)
    assert isinstance(selected, ChineseCLIPConfig)
    processor = NativeProcessor.load(tmp_path, subfolder="nested/chinese_clip", local_files_only=True)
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


def test_chinese_clip_bidirectional_reference():
    oracle = pytest.importorskip("transformers")
    reference = oracle.ChineseCLIPModel(oracle.ChineseCLIPConfig(**_options())).eval()
    native = ChineseCLIPModel(ChineseCLIPConfig(**_options())).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    inputs = {
        "input_ids": torch.tensor([[2, 5, 6, 3], [2, 7, 3, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
        "token_type_ids": torch.tensor([[0, 1, 1, 1], [0, 0, 0, 0]]),
        "pixel_values": torch.randn(1, 3, 48, 48),
    }
    with torch.inference_mode():
        expected = reference(**inputs)
        result = native(**inputs)
        for field in ("text_embeds", "image_embeds", "logits_per_image", "logits_per_text"):
            torch.testing.assert_close(result[field], expected[field], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_chinese_clip_vision_only(tmp_path, recipe):
    from gptqmodel.models.ports.chinese_clip.configuration import ChineseCLIPVisionConfig
    from gptqmodel.models.ports.chinese_clip.modeling import ChineseCLIPVisionModel

    source = tmp_path / "vision"
    config = ChineseCLIPVisionConfig(**_options()["vision_config"])
    dense = ChineseCLIPVisionModel(config).eval().bfloat16()
    state = dense.state_dict()
    state["encoder.layers.0.self_attn.q_proj.weight"] = state.pop("encoder.layers.0.self_attn.q.weight")
    state["post_layernorm.weight"] = state.pop("final_layernorm.weight")
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 48}))
    assert isinstance(NativeConfig.load(source), ChineseCLIPVisionConfig)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16),
                   "hub": HubConfig(offline=True)}
    placement = PlacementConfig(device="cpu")
    quant = recipe(bits=4, group_size=16, placement=placement, fallback=None)
    working = GPTQModel.load(source, quantization=quant, **options)
    images = torch.randint(0, 256, (5, 3, 39, 51), generator=torch.Generator().manual_seed(45), dtype=torch.uint8)
    rows = [dict(working.processor(images=image)) for image in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert {key for key in tensors.keys() if key.endswith(".qweight")} == {
            f"encoder.layers.{i}.{name}.qweight" for i in range(2) for name in _PROJECTIONS
        }
    packed = GPTQModel.load(target, placement=placement, **options)
    assert packed.tokenizer is None
    pixels = packed.processor(images=images[-1]).pixel_values.bfloat16()
    with torch.inference_mode():
        result = packed.model(pixel_values=pixels)
        expected = working.model(pixel_values=pixels)
        assert result.last_hidden_state.shape == (1, 10, 32)
        assert result.pooler_output.shape == (1, 32)
        for key in ("last_hidden_state", "pooler_output"):
            torch.testing.assert_close(result[key], expected[key], atol=0, rtol=0)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("pooling", [True, False])
def test_chinese_clip_text_without_tokenizer(tmp_path, recipe, pooling):
    from gptqmodel.models.ports.chinese_clip.configuration import ChineseCLIPTextConfig
    from gptqmodel.models.ports.chinese_clip.modeling import ChineseCLIPTextModel

    config = ChineseCLIPTextConfig(**_options()["text_config"], add_pooling_layer=pooling, attn_implementation="eager")
    dense = ChineseCLIPTextModel(config).eval().bfloat16()
    source = tmp_path / "text"
    state = dense.state_dict()
    state["embeddings.word_embeddings.weight"] = state.pop("embeddings.token_embedding.weight")
    state["encoder.layer.0.attention.self.query.weight"] = state.pop("encoder.layer.0.attention.self.q.weight")
    dense.save(source, state_dict=state)
    args = {
        "input_ids": torch.tensor([[2, 5, 6, 3], [2, 7, 3, 0]]),
        "attention_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]]),
        "token_type_ids": torch.tensor([[0, 1, 1, 1], [0, 0, 0, 0]]),
    }
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16),
               "hub": HubConfig(offline=True)}
    cpu = PlacementConfig(device="cpu")
    loaded = GPTQModel.load(source, placement=cpu, **options)
    with torch.inference_mode():
        expected = dense(**args, position_ids=torch.arange(4)[None])
        actual = loaded.model(**args)
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
        torch.testing.assert_close(actual.pooler_output, expected.pooler_output, atol=0, rtol=0)
    quant = recipe(bits=4, group_size=16, placement=cpu, fallback=None)
    working = GPTQModel.load(source, quantization=quant, **options)
    rows = [{key: value[i:i + 1] for key, value in args.items()} for i in range(2)]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    packed = GPTQModel.load(target, placement=cpu, **options)
    assert packed.tokenizer is None
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert len([key for key in tensors.keys() if key.endswith(".qweight")]) == 12
    with torch.inference_mode():
        result = packed.model(**args)
        assert result.last_hidden_state.shape == (2, 4, 32)
        assert (result.pooler_output is not None) == pooling
        torch.testing.assert_close(result.last_hidden_state, working.model(**args).last_hidden_state, atol=0, rtol=0)
