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
from gptqmodel.models.definitions.seggpt import SegGptQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.seggpt.checkpoint import checkpoint_key, normalize_checkpoint_state
from gptqmodel.models.ports.seggpt.configuration import SegGptConfig
from gptqmodel.models.ports.seggpt.modeling import SegGptForImageSegmentation, SegGptModel
from gptqmodel.weight_loader import safe_open


_PORT = Path(__file__).parents[1] / "fixtures" / "ports" / "seggpt"
_TINY = json.loads((_PORT / "config.json").read_text())
_TINY.update(
    hidden_size=32,
    num_attention_heads=2,
    mlp_dim=128,
    decoder_hidden_size=8,
    num_hidden_layers=3,
    merge_index=1,
    intermediate_hidden_state_indices=[1, 2],
    image_size=[64, 32],
)
_PROJECTIONS = {"self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"}


def test_seggpt_released_projection_plan():
    config = SegGptConfig.load(Path(__file__).parents[1] / "fixtures" / "ports" / "seggpt")
    with torch.device("meta"):
        model = SegGptForImageSegmentation(config)
        encoder = SegGptModel(config)
    assert len(encoder.state_dict()) == 346
    assert not hasattr(encoder, "decoder")
    assert len(model.state_dict()) == 354
    assert model.embeddings.position_embeddings.shape == (1, 197, 1024)
    plan = ModulePlan.from_tree(SegGptQModel.module_tree)
    for idx, layer in enumerate(model.encoder.layers):
        owners = {name for name, module in layer.named_modules() if isinstance(module, torch.nn.Linear)}
        assert {name for name in owners if (entry := plan.find(name)) and entry.quantize} == _PROJECTIONS

    with pytest.raises(ValueError, match="Multiple"):
        normalize_checkpoint_state(
            {"model.encoder.layers.0.attention.qkv.weight": None, "encoder.layers.0.self_attn.fused_qkv.weight": None}
        )


def test_prompt_merge():
    m = SegGptForImageSegmentation(SegGptConfig(**_TINY)).eval()
    seen = []
    for layer in m.encoder.layers:
        layer.register_forward_pre_hook(lambda mod, args: seen.append(args[0].shape[0]))
    x = torch.randn(2, 3, 32, 32)
    y = m(x, x, x).pred_masks
    assert y.shape == (2, 3, 64, 32) and seen == [4, 4, 2]
    with pytest.raises(ValueError, match="matching"):
        m(x, x, x[:1])


@torch.inference_mode()
def test_seggpt_encoder_outputs():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    oracle = reference.SegGptModel(reference.SegGptConfig(**_TINY, attn_implementation="eager")).eval()
    model = SegGptModel(SegGptConfig(**_TINY)).eval()
    model.load_state_dict(normalize_checkpoint_state(oracle.state_dict()))
    inputs = [torch.randn(2, 3, 32, 32) for _ in range(3)]
    expected = oracle(*inputs, output_hidden_states=True)
    actual = model(*inputs, output_hidden_states=True)
    torch.testing.assert_close(dict(actual), dict(expected))
    assert [grid.size(0) for grid in actual.hidden_states] == [4, 4, 2, 2]
    assert model(*inputs).hidden_states is None


@pytest.mark.parametrize("model_cls", [SegGptModel, SegGptForImageSegmentation])
@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_seggpt_nested_checkpoint_and_packed_reload(tmp_path, recipe, model_cls):
    source = tmp_path / "variants/base"
    dense = model_cls(SegGptConfig(**_TINY)).eval().bfloat16()
    state = dense.state_dict()
    for name in ("model.encoder.layers.0.attention.qkv.weight", "model.embeddings.mask_token"):
        state[name] = state.pop(checkpoint_key(name))
    dense.save(source, state_dict=state)

    prep = json.loads((_PORT / "preprocessor_config.json").read_text())
    prep["size"] = {"height": 32, "width": 32}
    (source / "preprocessor_config.json").write_text(json.dumps(prep))
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None)
    working = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="variants/base", offline=True), **options)
    rng = torch.Generator().manual_seed(61)
    images = torch.randint(0, 256, (5, 3, 61, 59), generator=rng, dtype=torch.uint8)
    rows = [dict(working.processor(im, prompt_images=im, prompt_masks=im, return_tensors="pt")) for im in images[:4]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"encoder.layers.{idx}.{name}" for idx in range(3) for name in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert type(packed.model) is model_cls
    assert packed.tokenizer is None

    inputs = packed.processor(images[-1], prompt_images=images[0], prompt_masks=images[1])
    assert inputs.pixel_values.shape == (1, 3, 32, 32)
    with torch.inference_mode():
        args = {k: v.bfloat16() for k, v in inputs.items()}
        torch.testing.assert_close(dict(packed(**args)), dict(working(**args)), atol=0, rtol=0)
        batch = {k: torch.cat((v, v if k == "pixel_values" else v.flip(-1))) for k, v in args.items()}
        result = dict(packed(**batch, feature_ensemble=True))
        torch.testing.assert_close(result, dict(working(**batch, feature_ensemble=True)), atol=0, rtol=0)


@pytest.mark.parametrize("index, expected", [(0, [2, 2, 13, 13]), (2, [7.5] * 4)])
def test_ensemble_shares_query_attention_within_each_stream(index, expected):
    from gptqmodel.models.ports.seggpt.modeling import PromptLayer

    layer = PromptLayer(SegGptConfig(**_TINY), index)
    delta = torch.tensor([1., 3., 9., 17.])[:, None, None, None].expand(-1, 4, 2, 32)
    layer.self_attn.register_forward_hook(lambda *args: delta)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.zero_()
        x = torch.randn_like(delta)
        result = layer(x, feature_ensemble=True) - x
        torch.testing.assert_close(result[:, :2], delta[:, :2])
        shared = torch.tensor(expected, dtype=x.dtype)[:, None, None, None]
        torch.testing.assert_close(result[:, 2:], shared.expand_as(result[:, 2:]))
        torch.testing.assert_close(layer(x), x + delta)


def test_merge_pairs_the_same_example_across_streams():
    from gptqmodel.models.ports.seggpt.modeling import PromptLayer

    layer = PromptLayer(SegGptConfig(**_TINY), 1)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.zero_()
        streams = torch.tensor([1.0, 3.0, 9.0, 17.0])[:, None, None, None].expand(-1, 4, 2, 32)
        merged = layer(streams)
        torch.testing.assert_close(merged[:, 0, 0, 0], torch.tensor([5.0, 10.0]))
        layer.self_attn.register_forward_hook(lambda *args: streams)
        pooled = layer(streams, feature_ensemble=True)
        torch.testing.assert_close(pooled[:, 2, 0, 0], torch.tensor([12.5, 17.5]))


def test_prompt_mask_preserves_binary_edges():
    from PIL import Image

    from gptqmodel.models.ports.seggpt.processing import SegGptProcessor

    processor = SegGptProcessor.load(_PORT)
    example = Image.new("RGB", (5, 5))
    mask = Image.new("L", (5, 5))
    mask.paste(255, (2, 0, 5, 5))
    batch = processor(example, prompt_images=example, prompt_masks=mask)
    assert batch.prompt_masks.shape == (1, 3, 448, 448)
    torch.testing.assert_close(batch.prompt_masks[0, 0].unique(), torch.tensor([-0.485, 0.515]) / 0.229)
