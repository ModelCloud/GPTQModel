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
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.bridgetower import BridgeTowerQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bridgetower.configuration import BridgeTowerConfig
from gptqmodel.models.ports.bridgetower.modeling import (
    BridgeTowerForImageAndTextRetrieval,
    BridgeTowerForMaskedLM,
    BridgeTowerModel,
)
from gptqmodel.models.ports.bridgetower.processing import BridgeTowerImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear

from .owl_fixtures import TINY, write_clip_tokenizer


TARGETS = {"self_attn.fused_qkv", "self_attn.out", "mlp.up", "mlp.down"}


def test_legacy_dispatch_is_unambiguous():
    payload = json.loads((Path(__file__).parents[1] / "fixtures/ports/bridgetower/config.json").read_text())
    payload.pop("model_type")
    payload.pop("architectures")
    assert local_model_loader_for_config(payload) is BridgeTowerQModel.loader
    for changes in (
        {"model_type": "clip"},
        {"architectures": ["Other"]},
        {"vision_config": {}},
        {"text_config": None},
    ):
        assert local_model_loader_for_config({**payload, **changes}) is not BridgeTowerQModel.loader


def test_bridgetower_request_resize_alignment():
    processor = BridgeTowerImageProcessor(do_center_crop=False)
    image = torch.zeros(3, 288, 480, dtype=torch.uint8)
    aligned = processor(image, size_divisor=16, return_tensors="pt")
    assert aligned.pixel_values.shape == (1, 3, 272, 464)
    assert processor(image, return_tensors="pt").pixel_values.shape == (1, 3, 256, 448)


def test_wide_image_clamps_before_alignment():
    processor = BridgeTowerImageProcessor()
    result = processor(torch.zeros(3, 288, 480, dtype=torch.uint8), do_center_crop=False, return_tensors="pt")
    assert result.pixel_values.shape == (1, 3, 256, 448)


def test_bridgetower_release():
    config = BridgeTowerConfig.load(Path(__file__).parents[1] / "fixtures/ports/bridgetower")
    with torch.device("meta"):
        model = BridgeTowerForImageAndTextRetrieval(config)
    plan = ModulePlan.from_tree(BridgeTowerQModel.module_tree)
    assert len(model.vision_model.layers) == 12
    for layer in model.vision_model.layers:
        owners = {k.rpartition(".")[0] for k in layer.state_dict()}
        assert {k for k in owners if plan.find(k).quantize} == TARGETS
        assert owners - TARGETS == {"input_layernorm", "post_attn_layernorm"}


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture", [BridgeTowerForImageAndTextRetrieval, BridgeTowerForMaskedLM, BridgeTowerModel])
def test_bridgetower_reload(tmp_path, recipe, architecture):
    config = BridgeTowerConfig(
        hidden_size=64,
        num_hidden_layers=2,
        text_config=dict(TINY["text_config"], hidden_size=64, num_hidden_layers=2),
        vision_config=TINY["vision_config"],
    )
    native = architecture(config).eval()
    features = architecture is BridgeTowerModel
    prefix = "" if features and recipe is GPTQConfig else "bridgetower."
    state = {prefix + key: value for key, value in native.state_dict().items()}
    if prefix and architecture is not BridgeTowerForImageAndTextRetrieval:
        state["itm_score.fc.weight"] = torch.zeros(2, 128)
    if prefix and architecture is not BridgeTowerForMaskedLM:
        state["mlm_score.bias"] = torch.zeros(config.text_config.vocab)
    state[prefix + "vision_model.visual.transformer.resblocks.0.attn.in_proj_weight"] = state.pop(
        prefix + "vision_model.layers.0.self_attn.fused_qkv.weight"
    )
    native.save(tmp_path, state_dict=state)
    if not features:
        BridgeTowerImageProcessor(size={"shortest_edge": 64}, crop_size={"height": 64, "width": 64}).save(tmp_path)
        write_clip_tokenizer(tmp_path)
    options = {
        "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
        "backend": BACKEND.TORCH,
        "hub": HubConfig(offline=True),
    }
    quant = recipe(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    images = torch.randint(0, 256, (3, 3, 72, 80), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    assert isinstance(loaded.model, architecture)
    if features:
        payload = json.loads((tmp_path / "config.json").read_text())
        assert local_model_loader_for_config(payload).model_class.endswith(".BridgeTowerModel")
        dense_options = {**options, "dtypes": DtypeConfig(compute=torch.float32)}
        dense = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), **dense_options)
        torch.testing.assert_close(dense.model.state_dict(), native.state_dict(), rtol=0, atol=0)
        rows = [{"pixel_values": torch.randn(1, 3, 64, 64, dtype=torch.bfloat16)} for _ in range(3)]
    else:
        rows = [dict(loaded.processor(image, return_tensors="pt")) for image in images]
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"vision_model.layers.{i}.{path}" for i in range(2) for path in TARGETS
    }
    with torch.inference_mode():
        if features:
            ids = torch.tensor([[0, 4, 2, 1], [0, 7, 6, 2]])
            args = {
                "input_ids": ids,
                "attention_mask": ids.ne(1).long(),
                "pixel_values": torch.cat([r["pixel_values"] for r in rows[:2]]),
            }
            actual = packed.model(**args)
            expected = loaded.model(**args)
            assert actual.text_features.shape == (2, 4, 64)
            assert actual.image_features.shape == (2, 65, 64)
            text = packed.model.cross_modal_text_pooler(actual.text_features)
            image = packed.model.cross_modal_image_pooler(actual.image_features)
            torch.testing.assert_close(actual.pooler_output, torch.cat((text, image), -1), rtol=0, atol=0)
            for key in ("text_features", "image_features", "pooler_output"):
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
            return
        args = packed.processor(images, text=["a", "a b", "b"], return_tensors="pt")
        args["pixel_values"] = args["pixel_values"].bfloat16()
        result = packed.model(**args).logits
        assert result.isfinite().all()
        torch.testing.assert_close(result, loaded.model(**args).logits, rtol=0, atol=0)
        if architecture is BridgeTowerForMaskedLM:
            assert result.shape == (*args["input_ids"].shape, config.text_config.vocab)
            assert packed.model.mlm_score.decoder.weight is not packed.model.get_input_embeddings().weight
            torch.testing.assert_close(packed.model.mlm_score.state_dict(), native.mlm_score.bfloat16().state_dict())
        else:
            assert result.shape == (3, 2)
            torch.testing.assert_close(packed.model.itm_score.weight, native.itm_score.weight.bfloat16())


def test_bridgetower_shortest_edge_crop(tmp_path):
    processor = BridgeTowerImageProcessor(crop_size={"shortest_edge": 128})
    processor.save(tmp_path)
    loaded = BridgeTowerImageProcessor.load(tmp_path)
    image = torch.arange(3 * 288 * 480, dtype=torch.uint8).reshape(3, 288, 480)
    pixels = loaded(image, return_tensors="pt").pixel_values
    expected = loaded(image, crop_size={"height": 128, "width": 128}, return_tensors="pt").pixel_values
    assert pixels.shape == (1, 3, 128, 128)
    torch.testing.assert_close(pixels, expected)
