# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch
from PIL import Image

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.superglue import SuperGlueQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.superglue.configuration import SuperGlueConfig
from gptqmodel.models.ports.superglue.modeling import SuperGlueForKeypointMatching, normalize_checkpoint_state
from gptqmodel.models.ports.superglue.processing import SuperGlueProcessor
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "superglue"


def test_graph_inventory():
    with torch.device("meta"):
        model = SuperGlueForKeypointMatching(SuperGlueConfig.load(_RELEASE))
    assert len(model.state_dict()) == 363
    plan = ModulePlan.from_tree(SuperGlueQModel.module_tree)
    for layer in model.gnn.layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in paths if plan.find(name).quantize} == {
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.out",
            "mlp.up",
            "mlp.down",
        }
        assert "!" in plan.find("mlp.batch_norm").flags
        assert SuperGlueQModel.awq_fold_declarations(None, layer) == []
    with pytest.raises(ValueError):
        normalize_checkpoint_state(
            {"gnn.layers.0.attention.self.query.weight": 1, "gnn.layers.0.self_attn.q.weight": 2}
        )


def test_pair_processor_and_empty_views():
    processor = SuperGlueProcessor.load(_RELEASE)
    image = Image.new("RGB", (32, 48))
    pixels = processor([image, image], size={"width": 64, "height": 48}).pixel_values
    assert pixels.shape == (1, 2, 3, 48, 64)
    with pytest.raises(ValueError):
        processor([image])
    model = SuperGlueForKeypointMatching(SuperGlueConfig(gnn_layers_types=["self", "cross"])).eval()
    with torch.no_grad():
        model.keypoint_detector.keypoint_decoder.conv_score_b.bias[-1] = 100
        assert model(pixels).matches.shape == (1, 2, 0)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_packed_pair(tmp_path, method):
    source = tmp_path / "source"
    with torch.random.fork_rng():
        torch.manual_seed(4)
        model = SuperGlueForKeypointMatching(
            SuperGlueConfig(gnn_layers_types=["self", "cross"], sinkhorn_iterations=10)
        ).eval()
        # Seed a single maximum per SuperPoint cell for predictable calibration.
        with torch.no_grad():
            model.keypoint_detector.keypoint_decoder.conv_score_b.bias[36] = 6
        model.save(source)
        SuperGlueProcessor.load(_RELEASE).save(source)
        pixels = torch.rand(1, 2, 1, 64, 64)
    options = {
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16)
    }
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapped = GPTQModel.load(source, quantization=quant, **options)
    wrapped.quantize(
        CalibrationConfig(dataset=[{"pixel_values": pixels}], batch_size=1, min_length=1), backend=BACKEND.TORCH
    )
    target = tmp_path / "target"
    wrapped.save(target)
    with safe_open(target / "model.safetensors", framework="pt", device="cpu") as f:
        assert sum(name.endswith(".qweight") for name in f.keys()) == 12
    loaded = GPTQModel.load(target, placement=PlacementConfig(device="cpu"), **options)
    with torch.no_grad():
        actual = loaded.model(pixels)
        assert actual.matches.numel() > 0
        torch.testing.assert_close(actual, wrapped.model(pixels), rtol=0, atol=0)


def test_mutual_transport_ignores_padding_and_keeps_pairs_separate():
    config = SuperGlueConfig(gnn_layers_types=["self", "cross"])
    model = SuperGlueForKeypointMatching(config).eval()
    basis = torch.eye(3) * 16
    features = torch.stack([basis, basis.flip(0), basis, basis])
    mask = torch.ones(4, 3, dtype=torch.bool)
    mask[1, 2] = False
    with torch.no_grad():
        matches, scores = model.assign(features, mask)
    assert matches.tolist() == [[-1, 1, 0], [2, 1, -1], [0, 1, 2], [0, 1, 2]]
    assert (scores[matches >= 0] > 0.9).all()
    assert (scores[matches < 0] == 0).all()


@pytest.mark.parametrize("cross", [False, True])
@torch.inference_mode()
def test_graph_attention_respects_view_boundaries_and_padding(cross):
    from gptqmodel.models.ports.superglue.modeling import GraphBlock

    with torch.random.fork_rng():
        torch.manual_seed(33)
        layer = GraphBlock(cross).eval()
        data = torch.randn(4, 5, 256)
    lengths = (2, 5, 4, 1)
    valid = torch.arange(5)[None, :] < torch.tensor(lengths)[:, None]
    seen = []
    handle = layer.self_attn.out.register_forward_pre_hook(lambda _, inputs: seen.append(inputs[0]))
    try:
        layer(data, point_mask=valid)
    finally:
        handle.remove()
    for view, query in enumerate(data):
        other = view ^ int(cross)
        source = data[other, :lengths[other]]
        attn = layer.self_attn
        for head in range(4):
            span = slice(head * 64, (head + 1) * 64)
            dots = attn.q(query)[:, span] @ attn.k(source)[:, span].T
            expected = (dots / 8).softmax(-1) @ attn.v(source)[:, span]
            torch.testing.assert_close(seen[0][view, :, span], expected)
