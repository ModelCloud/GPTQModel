# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.timesformer import TimesformerQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.timesformer.checkpoint import checkpoint_key
from gptqmodel.models.ports.timesformer.configuration import TimesformerConfig
from gptqmodel.models.ports.timesformer.modeling import TimesformerForVideoClassification
from gptqmodel.weight_loader import safe_open


_TINY = {
    "image_size": 16,
    "num_frames": 4,
    "patch_size": 4,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_labels": 5,
}
_PROJECTIONS = {
    "temporal_attn.fused_qkv", "temporal_attn.out", "temporal_projection",
    "self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down",
}


def test_timesformer_released_projection_plan():
    config = TimesformerConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "timesformer")
    with torch.device("meta"):
        model = TimesformerForVideoClassification(config)
    assert len(model.state_dict()) == 249
    assert model.classifier.weight.shape == (400, 768)
    plan = ModulePlan.from_tree(TimesformerQModel.module_tree)
    for layer in model.timesformer.encoder.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in owners if plan.find(name).quantize} == _PROJECTIONS
        assert owners - _PROJECTIONS == {"temporal_layernorm", "input_layernorm", "post_attention_layernorm"}


@torch.inference_mode()
def test_timesformer_classifier_matches_reference():
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    opts = dict(**_TINY, attn_implementation="eager")
    with torch.random.fork_rng():
        torch.manual_seed(2026)
        reference = oracle.TimesformerForVideoClassification(oracle.TimesformerConfig(**opts)).eval()
        reference.timesformer.embeddings.time_embeddings.normal_(std=0.05)
    native = TimesformerForVideoClassification(TimesformerConfig(**opts)).eval()
    weights = {checkpoint_key(key): value for key, value in reference.state_dict().items()}
    native.load_state_dict(weights, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 4 * 3 * 16 * 16).reshape(2, 4, 3, 16, 16)
    inputs = {"pixel_values": pixels, "output_hidden_states": True, "output_attentions": True}
    actual, expected = native(**inputs), reference(**inputs)
    for field in ("logits", "hidden_states", "attentions"):
        torch.testing.assert_close(actual[field], expected[field], rtol=2e-5, atol=2e-6)
    with pytest.raises(ValueError, match="frame count"):
        native(pixels[:, :-1])


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_timesformer_nested_checkpoint_and_packed_reload(tmp_path, recipe):
    source = tmp_path / "variants/base"
    dense = TimesformerForVideoClassification(TimesformerConfig(**_TINY)).eval().bfloat16()
    state = dense.state_dict()
    state["timesformer.encoder.layer.0.temporal_attention.attention.qkv.weight"] = state.pop(
        "timesformer.encoder.layers.0.temporal_attn.fused_qkv.weight"
    )
    dense.save(source, state_dict=state, save_original_format=False)
    direct = TimesformerForVideoClassification.load(source, local_files_only=True, dtype=torch.bfloat16)
    torch.testing.assert_close(direct.state_dict(), dense.state_dict(), rtol=0, atol=0)
    (source / "preprocessor_config.json").write_text(json.dumps({"size": 16, "crop_size": 16}), encoding="utf-8")
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, device="cpu", fallback=None)
    working = GPTQModel.load(tmp_path, quant=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    clips = torch.randint(0, 256, (5, 4, 3, 21, 19), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, return_tensors="pt")) for im in clips[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"timesformer.encoder.layers.{idx}.{name}" for idx in range(2) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, device="cpu", hub=HubConfig(offline=True), **options)
    assert packed.tokenizer is None
    inputs = packed.processor(clips[-1], return_tensors="pt")
    assert inputs.pixel_values.shape == (1, 4, 3, 16, 16)
    with torch.inference_mode():
        torch.testing.assert_close(packed(**inputs).logits, working(**inputs).logits, atol=0, rtol=0)


@pytest.mark.parametrize("options", [{"attention_type": "space_only"}, {"num_frames": 0}])
def test_timesformer_requires_divided_attention(options):
    with pytest.raises(ValueError, match="divided space-time"):
        TimesformerConfig(**options)
