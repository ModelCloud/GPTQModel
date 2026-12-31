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
from gptqmodel.models.definitions.swiftformer import SwiftFormerQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.swiftformer.checkpoint import normalize_checkpoint_state
from gptqmodel.models.ports.swiftformer.configuration import SwiftFormerConfig
from gptqmodel.models.ports.swiftformer.modeling import SwiftFormerForImageClassification, SwiftFormerModel
from gptqmodel.models.ports.vit.processing import ViTImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "swiftformer"
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.proj", "self_attn.out"}


def test_swiftformer_release_inventory():
    with torch.device("meta"):
        model = SwiftFormerForImageClassification(SwiftFormerConfig.load(_RELEASE))
        features = SwiftFormerModel(SwiftFormerConfig.load(_RELEASE))
    assert len(model.state_dict()) == 436
    assert len(features.state_dict()) == 427
    assert set(features.state_dict()) == {
        name for name in model.state_dict() if not name.startswith(("head.", "dist_head.", "norm."))
    }
    assert model.head.weight.shape == model.dist_head.weight.shape == (1000, 512)
    plan = ModulePlan.from_tree(SwiftFormerQModel.module_tree)
    for layer, width in zip(model.encoder.layers, [64, 128, 320, 512], strict=True):
        assert layer.self_attn.w_g.shape == (width, 1)
        linear = {k for k, v in layer.named_modules() if isinstance(v, torch.nn.Linear)}
        assert linear == _TARGETS
        assert all(plan.find(k).quantize for k in linear)
        assert SwiftFormerQModel.awq_fold_declarations(None, layer) == []
    with pytest.raises(ValueError, match="Multiple"):
        normalize_checkpoint_state(
            {"swiftformer.encoder.network.4.blocks.11.attn.to_key.weight": 1, "encoder.layers.2.self_attn.k.weight": 2}
        )


@torch.inference_mode()
def test_rectangular_reference_states_and_averaged_heads():
    ref = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng():
        torch.manual_seed(7)
        opts = {"embed_dims": [32, 32, 64, 64], "depths": [4, 4, 12, 6], "num_labels": 5, "layer_scale_init_value": 0.5}
        oracle = ref.SwiftFormerForImageClassification(ref.SwiftFormerConfig(**opts)).eval()
        model = SwiftFormerForImageClassification(SwiftFormerConfig(**opts)).eval()
        model.load_state_dict(normalize_checkpoint_state(oracle.state_dict()))
        x = torch.randn(2, 3, 65, 80)
    actual = model(x, output_hidden_states=True)
    expected = oracle(x, output_hidden_states=True)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.logits, expected.logits)

    features = SwiftFormerModel(SwiftFormerConfig(**opts)).eval()
    features.load_state_dict(normalize_checkpoint_state(oracle.swiftformer.state_dict()))
    grid = features(x, output_hidden_states=True)
    torch.testing.assert_close(grid.hidden_states, expected.hidden_states)
    torch.testing.assert_close(grid.last_hidden_state, expected.hidden_states[-1])
    assert grid.last_hidden_state is grid.hidden_states[-1]
    assert list(features(x)) == ["last_hidden_state"]


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_class", [SwiftFormerForImageClassification, SwiftFormerModel])
def test_swiftformer_packed_reload(tmp_path, method, model_class):
    src = tmp_path / "assets"
    with torch.random.fork_rng():
        torch.manual_seed(51)
        model = SwiftFormerForImageClassification(SwiftFormerConfig(hidden_sizes=[32, 32, 64, 64], num_labels=5))
    state = model.state_dict()
    state["swiftformer.encoder.network.6.blocks.5.attn.to_query.weight"] = state.pop(
        "encoder.layers.3.self_attn.q.weight"
    )
    model.save(src, state_dict=state)
    if model_class is SwiftFormerModel:
        path = src / "config.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "architectures": ["SwiftFormerModel"]}))
    ViTImageProcessor.load(_RELEASE, size=64).save(src)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapper = GPTQModel.load(tmp_path, hub=HubConfig(subfolder="assets", offline=True), quantization=quant, **options)
    assert type(wrapper.model) is model_class
    image = torch.arange(3 * 56 * 70).reshape(3, 56, 70).byte()
    rows = [dict(wrapper.processor(image.roll(i, 1))) for i in range(3)]
    wrapper.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    saved = tmp_path / "packed"
    wrapper.save(saved)
    loaded = GPTQModel.load(saved, hub=HubConfig(offline=True), placement=PlacementConfig(device="cpu"), **options)
    targets = {f"encoder.layers.{i}.{name}" for i in range(4) for name in _TARGETS}
    assert {k for k, v in loaded.model.named_modules() if isinstance(v, BaseQuantLinear)} == targets
    assert type(loaded.model) is model_class
    restored = loaded.model.state_dict()
    if model_class is SwiftFormerModel:
        assert not any(name.startswith(("norm.", "head.", "dist_head.")) for name in restored)
    for key, value in model.state_dict().items():
        if model_class is SwiftFormerModel and key.startswith(("head.", "dist_head.", "norm.")):
            continue
        if key.rsplit(".", 1)[0] not in targets:
            expected = value.bfloat16() if value.is_floating_point() else value
            torch.testing.assert_close(restored[key], expected, atol=0, rtol=0)
    with torch.inference_mode():
        pixels = loaded.processor(image)
        torch.testing.assert_close(dict(pixels), rows[0], rtol=0, atol=0)
        actual = loaded(**pixels, output_hidden_states=True)
        expected = wrapper(**pixels, output_hidden_states=True)
        torch.testing.assert_close(dict(actual), dict(expected), atol=0, rtol=0)
