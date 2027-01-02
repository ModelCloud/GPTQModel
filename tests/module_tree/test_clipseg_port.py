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
from gptqmodel.models.definitions.clipseg import CLIPSegQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.clipseg.checkpoint import checkpoint_key, text_checkpoint_key, vision_checkpoint_key
from gptqmodel.models.ports.clipseg.configuration import CLIPSegConfig, CLIPSegTextConfig, CLIPSegVisionConfig
from gptqmodel.models.ports.clipseg.modeling import (
    CLIPSegForImageSegmentation,
    CLIPSegModel,
    CLIPSegTextModel,
    CLIPSegVisionModel,
)
from gptqmodel.models.ports.native.auto import NativeConfig, NativeProcessor
from gptqmodel.weight_loader import safe_open


_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
_ENCODER = "clip.vision_model.encoder.layers"


def _options(refined=True):
    tower = {"hidden_size": 32, "intermediate_size": 64, "num_attention_heads": 4, "num_hidden_layers": 2}
    return {
        "vision_config": dict(**tower, patch_size=16, image_size=32),
        "text_config": dict(**tower, vocab_size=64, max_position_embeddings=8, bos_token_id=1, eos_token_id=2),
        "extract_layers": [0, 1], "reduce_dim": 16, "decoder_intermediate_size": 32, "decoder_num_attention_heads": 2,
        "conditional_layer": 1, "projection_dim": 16, "use_complex_transposed_convolution": refined, "attn_implementation": "eager",
    }


def test_clipseg_decoder_heads():
    config = CLIPSegConfig(decoder_attn_heads=2)
    assert config.decoder_attn_heads == 2
    assert config.to_dict()["decoder_num_attention_heads"] == 2
    assert "decoder_attn_heads" not in config.to_dict()
    with pytest.raises(ValueError, match="Conflicting"):
        CLIPSegConfig(decoder_attn_heads=2, decoder_num_attention_heads=4)


def test_clipseg_released_plan():
    # CIDAS/clipseg-rd64-refined at 999e0328d9e10b484360c477313983f9afdd7050
    config = CLIPSegConfig.load(Path(__file__).parents[1] / "fixtures/ports/clipseg")
    with torch.device("meta"):
        model = CLIPSegForImageSegmentation(config)
    plan = ModulePlan.from_tree(CLIPSegQModel.module_tree)
    state = model.state_dict()
    assert len(state) == 462
    for layer in model.clip.vision_model.encoder.layers:
        owners = {name.rpartition(".")[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}
        assert CLIPSegQModel.awq_fold_declarations(None, layer) == []
    assert plan.find("self_attn.q_extra") is None

    released = {}
    fields = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "out": "out_proj", "up": "fc1", "down": "fc2"}
    for name, tensor in state.items():
        parts = name.split(".")
        if ".layers." in name:
            norms = ("post_attn_layernorm", "final_layernorm") if parts[0] == "decoder" else (
                "input_layernorm", "post_attn_layernorm"
            )
            parts[-2] = {**fields, norms[0]: "layer_norm1", norms[1]: "layer_norm2"}[parts[-2]]
        elif parts[-2] == "final_layernorm":
            parts[-2] = "post_layernorm" if parts[1] == "vision_model" else "final_layer_norm"
        key = ".".join(parts)
        assert checkpoint_key(key) == name
        released[key] = list(tensor.shape)
    released["clip.text_model.embeddings.position_ids"] = [1, 77]
    released["clip.vision_model.embeddings.position_ids"] = [1, 197]
    assert hashlib.sha256(json.dumps(released, sort_keys=True).encode()).hexdigest() == (
        "4f4c0b5f00e3ffa537c0fa36587851e8f23d42db23ee05dd5a11f3451139e938"
    )


@pytest.mark.parametrize("refined", [True, False])
@torch.inference_mode()
def test_clipseg_matches_reference(refined):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    reference = oracle.CLIPSegForImageSegmentation(oracle.CLIPSegConfig(**_options(refined))).eval()
    native = CLIPSegForImageSegmentation(CLIPSegConfig(**_options(refined))).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 3 * 48 * 48).reshape(2, 3, 48, 48)
    for prompt in (
        {"input_ids": torch.tensor([[1, 6, 63, 0], [1, 5, 9, 63]]), "attention_mask": torch.tensor([[1, 1, 1, 0], [1] * 4])},
        {"conditional_pixel_values": pixels.flip(0)},
        {"conditional_embeddings": torch.linspace(-2, 2, 32).reshape(2, 16)},
    ):
        inputs = dict(pixel_values=pixels, output_hidden_states=True, **prompt)
        actual, expected = native(**inputs), reference(**inputs)
        for name in ("logits", "pooled_output", "conditional_embeddings"):
            torch.testing.assert_close(actual[name], expected[name])
        torch.testing.assert_close(actual.decoder_output.hidden_states, expected.decoder_output.hidden_states)
    with pytest.raises(ValueError, match="per image"):
        native(pixel_values=pixels, conditional_embeddings=torch.zeros(1, 16))
    with pytest.raises(ValueError, match="Supply one"):
        native(pixel_values=pixels)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("task", ["vision", "paired", "mask"])
def test_clipseg_packed_reload(tmp_path, recipe, task):
    vision = task == "vision"
    source = tmp_path / "nested/clipseg"
    if vision:
        dense = CLIPSegVisionModel(CLIPSegVisionConfig(**_options()["vision_config"])).eval().bfloat16()
    elif task == "paired":
        dense = CLIPSegModel(CLIPSegConfig(architectures=["CLIPSegModel"], **_options())).eval().bfloat16()
    else:
        dense = CLIPSegForImageSegmentation(CLIPSegConfig(**_options())).eval().bfloat16()
    encoder = "encoder.layers" if vision else ("vision_model.encoder.layers" if task == "paired" else _ENCODER)
    state = dense.state_dict()
    state[f"{encoder}.0.self_attn.q_proj.weight"] = state.pop(f"{encoder}.0.self_attn.q.weight")
    if task == "mask":
        state["decoder.layers.0.layer_norm1.weight"] = state.pop("decoder.layers.0.post_attn_layernorm.weight")
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 48}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="nested/clipseg", offline=True), **options)
    images = torch.randint(0, 256, (5, 3, 39, 51), generator=torch.Generator().manual_seed(45), dtype=torch.uint8)
    rows = [dict(working.processor(image, return_tensors="pt")) for image in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    paths = {f"{encoder}.{i}.{name}" for i in range(2) for name in _PROJECTIONS}
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.rpartition(".")[0] not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(target, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    pixels = packed.processor(images[-1], return_tensors="pt").pixel_values
    assert pixels.shape == (1, 3, 48, 48)
    selected = NativeConfig.load(tmp_path, subfolder="nested/clipseg", local_files_only=True)
    assert isinstance(selected, CLIPSegVisionConfig if vision else CLIPSegConfig)
    processor = NativeProcessor.load(tmp_path, subfolder="nested/clipseg", local_files_only=True)
    torch.testing.assert_close(processor(images[-1]).pixel_values, pixels, atol=0, rtol=0)
    with torch.inference_mode():
        if vision:
            result = packed.model(pixel_values=pixels)
            assert result.last_hidden_state.shape == (1, 10, 32)
            assert result.pooler_output.shape == (1, 32)
            assert result.last_hidden_state.isfinite().all()
            torch.testing.assert_close(result, working.model(pixel_values=pixels), atol=0, rtol=0)
            return
        inputs = {"pixel_values": pixels, "input_ids": torch.tensor([[1, 6, 63]])}
        if task == "paired":
            scores = packed.model(**inputs).logits_per_text
            assert scores.shape == (1, 1) and scores.isfinite().all()
            torch.testing.assert_close(scores, working.model(**inputs).logits_per_text, atol=0, rtol=0)
            return
        logits = packed.model(**inputs).logits
        assert logits.shape == (1, 48, 48) and logits.isfinite().all()
        torch.testing.assert_close(logits, working.model(**inputs).logits, atol=0, rtol=0)


@pytest.mark.parametrize("size", [32, 48])
@torch.inference_mode()
def test_clipseg_vision_matches_reference(size):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    options = _options()["vision_config"]
    reference = oracle.CLIPSegVisionModel(oracle.CLIPSegVisionConfig(**options)).eval()
    native = CLIPSegVisionModel(CLIPSegVisionConfig(**options)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    pixels = torch.linspace(-1, 1, 3 * size * size).reshape(1, 3, size, size)
    expected = reference(pixels, interpolate_pos_encoding=True)
    actual = native(pixels)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output)


def test_clipseg_vision_norm_mapping():
    for root in ("", "vision_model.", "clip.vision_model."):
        assert vision_checkpoint_key(root + "post_layernorm.weight") == "final_layernorm.weight"
        assert vision_checkpoint_key(root + "encoder.layers.1.layer_norm1.bias") == "encoder.layers.1.input_layernorm.bias"


@pytest.mark.parametrize("refined,patch", [(False, [8, 16]), (True, (16, 16))])
@torch.inference_mode()
def test_clipseg_two_axis_patch_grid(refined, patch):
    options = _options(refined=refined)
    options["vision_config"]["patch_size"] = patch
    model = CLIPSegForImageSegmentation(CLIPSegConfig(**options)).eval()
    pixels = torch.randn(1, 3, 48, 48)
    result = model(pixel_values=pixels, conditional_embeddings=torch.randn(1, 16))
    assert result.logits.shape == (1, 48, 48)
    assert result.logits.isfinite().all()


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@torch.inference_mode()
def test_clipseg_text_reference(attention):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    options = _options()["text_config"]
    reference = oracle.CLIPSegTextModel(oracle.CLIPSegTextConfig(**options)).eval()
    native = CLIPSegTextModel(CLIPSegTextConfig(**options, attn_implementation=attention)).eval()
    native.load_state_dict({text_checkpoint_key("clip.text_model." + k): v for k, v in reference.state_dict().items()})
    ids = torch.tensor([[1, 8, 63, 63], [1, 7, 8, 63]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    expected = reference(input_ids=ids, attention_mask=mask)
    actual = native(input_ids=ids, attention_mask=mask)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_clipseg_text_pretokenized_reload(tmp_path, recipe):
    dense = CLIPSegTextModel(CLIPSegTextConfig(**_options()["text_config"])).eval().bfloat16()
    state = dense.state_dict()
    state["final_layer_norm.weight"] = state.pop("final_layernorm.weight")
    dense.save(tmp_path / "source", state_dict=state)
    placement = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16), "hub": HubConfig(offline=True),
    }
    quant = recipe(bits=4, group_size=16, placement=placement, fallback=None)
    working = GPTQModel.load(tmp_path / "source", quantization=quant, **options)
    generator = torch.Generator().manual_seed(918)
    rows = [{"input_ids": torch.randint(0, 64, (1, 8), generator=generator)} for _ in range(8)]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    target = tmp_path / "packed"
    working.save(target)
    with safe_open(target / "model.safetensors", framework="pt") as tensors:
        assert {k.removesuffix(".qweight") for k in tensors.keys() if k.endswith(".qweight")} == {
            f"encoder.layers.{i}.{name}" for i in range(2) for name in _PROJECTIONS
        }
        for key in ("embeddings.token_embedding.weight", "embeddings.position_embedding.weight", "final_layernorm.weight"):
            torch.testing.assert_close(tensors.get_tensor(key), dense.state_dict()[key], atol=0, rtol=0)
    packed = GPTQModel.load(target, placement=placement, **options)
    assert packed.tokenizer is None
    with torch.inference_mode():
        ids = torch.tensor([[1, 14, 63, 63]])
        actual = packed.model(input_ids=ids)
        torch.testing.assert_close(actual, working.model(input_ids=ids), atol=0, rtol=0)
        torch.testing.assert_close(actual.pooler_output, actual.last_hidden_state[:, 2])


def test_clipseg_paired_features(tmp_path):
    from gptqmodel.models.definitions.clipseg import CLIPSegFeaturesQModel

    options = _options()
    options.pop("extract_layers")
    model = CLIPSegModel(CLIPSegConfig(architectures=["CLIPSegModel"], **options)).eval()
    model.save(tmp_path, state_dict=model.state_dict())
    (tmp_path / "preprocessor_config.json").write_text("{}")
    wrapper = GPTQModel.load(
        tmp_path, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True),
        backend=BACKEND.TORCH, attn=EagerAttn(), dtypes=DtypeConfig(compute=torch.float32),
    )
    assert isinstance(wrapper, CLIPSegFeaturesQModel)
    plan = ModulePlan.from_tree(wrapper.module_tree)
    for layer in wrapper.model.vision_model.encoder.layers:
        owners = {name.rpartition(".")[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert wrapper.awq_fold_declarations(layer) == []
    ids = torch.tensor([[1, 4, 2], [1, 7, 2]])
    pixels = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        output = wrapper.model(input_ids=ids, pixel_values=pixels)
        text = model.text_projection(model.text_model(ids).pooler_output)
        image = model.visual_projection(model.vision_model(pixels).pooler_output)
        scores = torch.nn.functional.normalize(text) @ torch.nn.functional.normalize(image).T
        torch.testing.assert_close(output.logits_per_text, scores * model.logit_scale.exp())
        torch.testing.assert_close(output.logits_per_image, output.logits_per_text.T)
