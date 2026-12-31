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
from gptqmodel.models.definitions.lightglue import LightGlueQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.lightglue.configuration import LightGlueConfig
from gptqmodel.models.ports.lightglue.modeling import LightGlueForKeypointMatching, normalize_checkpoint_state
from gptqmodel.models.ports.lightglue.processing import LightGlueProcessor
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "lightglue"


def test_graph_inventory():
    with torch.device("meta"):
        model = LightGlueForKeypointMatching(LightGlueConfig.load(_RELEASE))
    assert len(model.state_dict()) == 329
    plan = ModulePlan.from_tree(LightGlueQModel.module_tree)
    for layer in model.encoder.layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in paths if plan.find(name).quantize} == {
            "self_attn.q",
            "self_attn.k",
            "self_attn.v",
            "self_attn.out",
            "mlp.up",
            "mlp.down",
            "cross_attn.q",
            "cross_attn.k",
            "cross_attn.v",
            "cross_attn.out",
            "cross_mlp.up",
            "cross_mlp.down",
        }
        assert "!" in plan.find("mlp.layernorm").flags
        assert LightGlueQModel.awq_fold_declarations(None, layer) == []
    with pytest.raises(ValueError):
        normalize_checkpoint_state(
            {"transformer_layers.0.self_attention.q_proj.weight": 1, "encoder.layers.0.self_attn.q.weight": 2}
        )


def test_pair_processor_and_empty_views():
    processor = LightGlueProcessor.load(_RELEASE)
    image = Image.new("RGB", (32, 48))
    pixels = processor([image, image], size={"width": 64, "height": 48}).pixel_values
    assert pixels.shape == (1, 2, 3, 48, 64)
    with pytest.raises(ValueError):
        processor([image])
    model = LightGlueForKeypointMatching(LightGlueConfig(num_hidden_layers=2)).eval()
    with torch.no_grad():
        model.keypoint_detector.keypoint_decoder.conv_score_b.bias[-1] = 100
        assert model(pixels).matches.shape == (1, 2, 0)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_packed_pair(tmp_path, method):
    source = tmp_path / "source"
    with torch.random.fork_rng():
        torch.manual_seed(4)
        model = LightGlueForKeypointMatching(LightGlueConfig(num_hidden_layers=2)).eval()
        # Seed a single maximum per SuperPoint cell for predictable calibration.
        with torch.no_grad():
            model.keypoint_detector.keypoint_decoder.conv_score_b.bias[36] = 6
        model.save(source)
        LightGlueProcessor.load(_RELEASE).save(source)
        pixels = torch.rand(1, 2, 1, 64, 64)
    options = {"backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None)
    wrapped = GPTQModel.load(source, quantization=quant, **options)
    wrapped.quantize(
        CalibrationConfig(dataset=[{"pixel_values": pixels}], batch_size=1, min_length=1), backend=BACKEND.TORCH
    )
    target = tmp_path / "target"
    wrapped.save(target)
    with safe_open(target / "model.safetensors", framework="pt", device="cpu") as f:
        assert sum(name.endswith(".qweight") for name in f.keys()) == 24
    loaded = GPTQModel.load(target, placement=PlacementConfig(device="cpu"), **options)
    with torch.no_grad():
        actual = loaded.model(pixels)
        assert actual.matches.numel() > 0
        torch.testing.assert_close(actual, wrapped.model(pixels), rtol=0, atol=0)


@torch.inference_mode()
def test_depth_and_width_decisions_restore_original_indices():
    model = LightGlueForKeypointMatching(LightGlueConfig(num_hidden_layers=2)).eval()
    states = torch.zeros(2, 4, 256)
    mask = torch.tensor([[True, False, True, False], [False, True, False, True]])
    phase = torch.zeros(2, 4, 64)
    matches = torch.full_like(mask, -1, dtype=torch.long)
    scores = torch.zeros(2, 4)
    prune = torch.ones_like(matches)
    model.token_confidence[0].token.bias.fill_(20)
    model.match(states, mask, phase, matches, scores, prune)
    assert prune.eq(1).all()
    model.token_confidence[0].token.bias.fill_(-20)
    model.match(states, mask, phase, matches, scores, prune)
    assert torch.equal(prune, 1 + mask.long())
    assert matches[~mask].eq(-1).all()
    assert scores[~mask].eq(0).all()


@torch.inference_mode()
def test_attention_uses_opposite_view_and_masks_padding():
    from gptqmodel.models.ports.lightglue.modeling import LightGlueAttn

    with torch.random.fork_rng():
        torch.manual_seed(17)
        layer = LightGlueAttn().eval()
        data = torch.randn(2, 4, 256)
    valid = torch.tensor([[True, True, True, True], [True, False, True, False]])
    actual = layer(data, valid)
    for side in (0, 1):
        source = data[1 - side, valid[1 - side]]
        heads = []
        for head in range(4):
            span = slice(64 * head, 64 * (head + 1))
            dots = layer.q(data[side])[:, span] @ layer.k(source)[:, span].T
            heads.append((dots / 8).softmax(-1) @ layer.v(source)[:, span])
        torch.testing.assert_close(actual[side], layer.out(torch.cat(heads, dim=-1)))


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_attention_matches_reference(backend, dtype):
    pytest.importorskip("transformers", minversion="5.26.0")
    from transformers.models.lightglue.configuration_lightglue import LightGlueConfig as RefConfig
    from transformers.models.lightglue.modeling_lightglue import LightGlueAttention

    from gptqmodel.models.ports.lightglue.modeling import LightGlueAttn

    with torch.random.fork_rng():
        torch.manual_seed(11)
        reference_config = RefConfig(num_hidden_layers=1, attn_implementation=backend)
        local_config = LightGlueConfig(num_hidden_layers=1, attn_implementation=backend)
        reference = LightGlueAttention(reference_config, 0).eval()
        local = LightGlueAttn(local_config).eval()
        x = torch.randn(2, 5, 256)
        phase = torch.randn(2, 5, 64)

    mapping = {
        "q.weight": "q_proj.weight",
        "q.bias": "q_proj.bias",
        "k.weight": "k_proj.weight",
        "k.bias": "k_proj.bias",
        "v.weight": "v_proj.weight",
        "v.bias": "v_proj.bias",
        "out.weight": "o_proj.weight",
        "out.bias": "o_proj.bias",
    }
    reference_state = dict(reference.named_parameters())
    with torch.no_grad():
        for name, parameter in local.named_parameters():
            parameter.copy_(reference_state[mapping[name]])

    reference = reference.to(dtype)
    local = local.to(dtype)
    x = x.to(dtype)
    phase = phase.to(dtype)
    valid = torch.tensor([[True, True, False, True, True], [False, True, True, True, False]])
    additive = torch.zeros(2, 1, 1, 5, dtype=dtype)
    additive.masked_fill_(~valid[:, None, None, :], torch.finfo(dtype).min)

    cosine, sine = phase.cos(), phase.sin()
    expected, _ = reference(x, position_embeddings=(cosine, sine), attention_mask=additive)
    actual = local(x, valid, phase[:, None])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    flipped_x = x.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
    flipped_mask = additive.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)
    expected, _ = reference(x, encoder_hidden_states=flipped_x, encoder_attention_mask=flipped_mask)
    actual = local(x, valid)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_model_accepts_sdpa_backend():
    config = LightGlueConfig(num_hidden_layers=1, attn_implementation="sdpa")
    model = LightGlueForKeypointMatching(config)
    assert model.config._attn_implementation == "sdpa"
