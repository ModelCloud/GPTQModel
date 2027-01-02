# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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
from gptqmodel.models.definitions.vjepa2 import VJEPA2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.vjepa2.checkpoint import checkpoint_key
from gptqmodel.models.ports.vjepa2.configuration import VJEPA2Config
from gptqmodel.models.ports.vjepa2.modeling import VJEPA2ForVideoClassification, VJEPA2Model
from gptqmodel.weight_loader import safe_open


_TINY = {
    "image_size": 16,
    "frames_per_clip": 4,
    "crop_size": 16,
    "patch_size": 4,
    "num_hidden_layers": 2,
    "num_attention_heads": 2,
    "hidden_size": 32,
    "mlp_ratio": 2,
    "pred_hidden_size": 32,
    "pred_mlp_ratio": 2.0,
    "pred_num_attention_heads": 2,
    "pred_num_hidden_layers": 1,
}
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_vjepa2_released_projection_plan():
    config = VJEPA2Config.load(Path(__file__).parents[1] / "fixtures" / "ports" / "vjepa2")
    with torch.device("meta"):
        model = VJEPA2Model(config)
    assert len(model.state_dict()) == 587
    assert model.predictor.prediction.weight.shape == (1024, 384)
    plan = ModulePlan.from_tree(VJEPA2QModel.module_tree)
    for layer in model.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}


@torch.inference_mode()
@pytest.mark.parametrize("masked", [False, True])
def test_vjepa2_features_and_predictions_match_reference(masked):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    with torch.random.fork_rng():
        torch.manual_seed(2026)
        reference = oracle.VJEPA2Model(oracle.VJEPA2Config(**opts)).eval()
        reference.predictor.embeddings.mask_tokens.normal_(std=0.05)
    native = VJEPA2Model(VJEPA2Config(**opts)).eval()
    weights = {checkpoint_key(key): value for key, value in reference.state_dict().items()}
    native.load_state_dict(weights, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 4 * 3 * 16 * 16).reshape(2, 4, 3, 16, 16)
    inputs = {"pixel_values_videos": pixels, "output_hidden_states": True, "output_attentions": True}
    if masked:
        inputs["context_mask"] = [torch.tensor([[2, 6, 19], [20, 0, 31]])]
        inputs["target_mask"] = [torch.tensor([[10, 3], [1, 18]])]
    actual, expected = native(**inputs), reference(**inputs)
    for field in ("last_hidden_state", "masked_hidden_state", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[field], expected[field], rtol=2e-5, atol=2e-6)
    for field in ("last_hidden_state", "target_hidden_state"):
        torch.testing.assert_close(actual.predictor_output[field], expected.predictor_output[field], rtol=2e-5, atol=2e-6)
    direct = native(pixels, skip_predictor=True)
    assert direct.predictor_output is None
    torch.testing.assert_close(direct.last_hidden_state, actual.last_hidden_state)
    with pytest.raises(ValueError, match="tubelets"):
        native(pixels[:, :-1])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_cls", [VJEPA2Model, VJEPA2ForVideoClassification])
def test_vjepa2_nested_checkpoint_and_packed_reload(tmp_path, recipe, model_cls):
    source = tmp_path / "variants/base"
    dense = model_cls(VJEPA2Config(**_TINY, num_labels=5, num_pooler_layers=1)).eval().bfloat16()
    state = dense.state_dict()
    state["encoder.layer.0.attention.query.weight"] = state.pop(
        "encoder.layers.0.self_attn.q.weight"
    )
    dense.save(source, state_dict=state, save_original_format=False)
    direct = model_cls.load(source, local_files_only=True, dtype=torch.bfloat16)
    torch.testing.assert_close(direct.state_dict(), dense.state_dict(), rtol=0, atol=0)
    (source / "video_preprocessor_config.json").write_text(json.dumps({"size": 16, "crop_size": 16}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    clips = torch.randint(0, 256, (5, 4, 3, 21, 19), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, return_tensors="pt")) for im in clips[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"encoder.layers.{idx}.{name}" for idx in range(2) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert (dest / "video_preprocessor_config.json").is_file()
    assert packed.tokenizer is None
    inputs = packed.processor(clips[-1], return_tensors="pt")
    assert inputs.pixel_values_videos.shape == (1, 4, 3, 16, 16)
    torch.testing.assert_close(inputs.pixel_values_videos, working.processor(clips[-1]).pixel_values_videos)
    with torch.inference_mode():
        actual, expected = packed(**inputs), working(**inputs)
        if model_cls is VJEPA2ForVideoClassification:
            assert actual.logits.shape == (1, 5)
            torch.testing.assert_close(actual.logits, expected.logits, atol=0, rtol=0)
            return
        torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=0, rtol=0)
        torch.testing.assert_close(actual.predictor_output.last_hidden_state, expected.predictor_output.last_hidden_state,
                                   atol=0, rtol=0)


def test_vjepa2_rejects_ambiguous_masks():
    model = VJEPA2Model(VJEPA2Config(**_TINY)).eval()
    clips = torch.zeros(2, 4, 3, 16, 16)
    indices = torch.tensor([[0], [1]])
    with pytest.raises(ValueError, match="one context mask"):
        model(clips, context_mask=[indices, indices])
    with pytest.raises(ValueError, match="each clip"):
        model(clips, target_mask=[indices[:1]])


@torch.inference_mode()
def test_vjepa2_bfloat16_rotary_attention_matches_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = _TINY | {"hidden_size": 128, "attn_implementation": "eager"}
    with torch.random.fork_rng():
        torch.manual_seed(17)
        reference = oracle.VJEPA2Model(oracle.VJEPA2Config(**opts)).eval().bfloat16()
        pixels = torch.randn(1, 4, 3, 16, 16, dtype=torch.bfloat16)
    native = VJEPA2Model(VJEPA2Config(**opts)).eval().bfloat16()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    expected = reference(pixels, skip_predictor=True, output_attentions=True)
    actual = native(pixels, skip_predictor=True, output_attentions=True)
    torch.testing.assert_close(actual.attentions[0], expected.attentions[0], rtol=0, atol=0)


@torch.inference_mode()
def test_vjepa2_attention_pooling_matches_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, num_labels=5, num_pooler_layers=2, attn_implementation="eager")
    with torch.random.fork_rng():
        torch.manual_seed(12)
        reference = oracle.VJEPA2ForVideoClassification(oracle.VJEPA2Config(**opts)).eval()
        pixels = torch.randn(2, 4, 3, 16, 16)
    native = VJEPA2ForVideoClassification(VJEPA2Config(**opts)).eval()
    native.load_state_dict({checkpoint_key(k): v for k, v in reference.state_dict().items()}, strict=True)
    torch.testing.assert_close(native(pixels).logits, reference(pixel_values_videos=pixels).logits)
