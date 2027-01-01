# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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
from gptqmodel.models.definitions.clip import text_checkpoint_key
from gptqmodel.models.definitions.xclip import XCLIPQModel, vision_checkpoint_key
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.clip.image_processing_pil_clip import CLIPImageProcessorPil
from gptqmodel.models.ports.xclip.modeling import (
    XCLIPConfig,
    XCLIPModel,
    XCLIPTextConfig,
    XCLIPTextModel,
    XCLIPVisionConfig,
    XCLIPVisionModel,
)
from gptqmodel.nn_modules.qlinear import BaseQuantLinear

from .owl_fixtures import TARGETS, TINY, write_clip_tokenizer


def test_xclip_released_plan():
    # microsoft/xclip-base-patch32 @ a2e27a78a2b5d802e894b8a1ef14f3a8ce490963
    config = XCLIPConfig.load(Path(__file__).parents[1] / "fixtures/ports/xclip")
    with torch.device("meta"):
        model = XCLIPModel(config)
    plan = ModulePlan.from_tree(XCLIPQModel.module_tree)
    assert len(model.vision_model.encoder.layers) == 12
    for layer in model.vision_model.encoder.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {owner for owner in owners if plan.find(owner) and plan.find(owner).quantize} == TARGETS
        assert owners - TARGETS == {
            "input_layernorm",
            "post_attn_layernorm",
            "message_fc",
            "message_ln",
            "message_attn.q",
            "message_attn.k",
            "message_attn.v",
            "message_attn.out",
        }


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("standalone", [True, False])
def test_xclip_video_calibration_and_dual_reload(tmp_path, recipe, standalone):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(924)
        vision = dict(
            TINY["vision_config"],
            num_frames=2,
            mit_num_attention_heads=4,
            mit_num_hidden_layers=1,
            mit_intermediate_size=64,
        )
        if standalone:
            native = XCLIPVisionModel(XCLIPVisionConfig(**vision)).eval()
        else:
            native = XCLIPModel(
                XCLIPConfig(
                    vision_config=vision,
                    text_config=TINY["text_config"],
                    projection_dim=32,
                    prompt_layers=1,
                    prompt_alpha=0.1,
                    prompt_num_attention_heads=4,
                    prompt_hidden_act="quick_gelu",
                )
            ).eval()
    prefix = "" if standalone else "vision_model."
    state = native.state_dict()
    first = prefix + "encoder.layers.0.self_attn."
    state[first + "q_proj.weight"] = state.pop(first + "q.weight")
    if standalone:
        state["pre_layernorm.weight"] = state.pop("pre_layrnorm.weight")
    else:
        state["text_model.final_layer_norm.weight"] = state.pop("text_model.final_layernorm.weight")
    native.save(tmp_path, state_dict=state)
    CLIPImageProcessorPil(size=64, crop_size=64).save(tmp_path)
    if not standalone:
        write_clip_tokenizer(tmp_path)
    options = {
        "dtypes": DtypeConfig(compute=torch.bfloat16),
        "attn": EagerAttn(),
        "backend": BACKEND.TORCH,
        "hub": HubConfig(offline=True),
    }
    quant = recipe(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=recipe is GPTQConfig))
    loaded = GPTQModel.load(tmp_path, quantization=quant, **options)
    images = torch.randint(0, 256, (3, 2, 3, 72, 80), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    rows = [dict(loaded.processor(image, return_tensors="pt")) for image in images]
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, placement=PlacementConfig(device="cpu"), **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"{prefix}encoder.layers.{i}.{path}" for i in range(2) for path in TARGETS
    }
    if standalone:
        assert packed.tokenizer is None
        with torch.inference_mode():
            pixels = packed.processor(images, return_tensors="pt").pixel_values.bfloat16()
            output = packed.model(pixel_values=pixels)
            assert output.last_hidden_state.shape == (6, 65, 64)
            assert output.pooler_output.shape == (6, 64)
            torch.testing.assert_close(output, loaded.model(pixel_values=pixels.flatten(0, 1)), atol=0, rtol=0)
            with pytest.raises(ValueError, match="configured number of frames"):
                packed.model(pixel_values=pixels[:, :1])
            with pytest.raises(ValueError, match="complete clips"):
                packed.model(pixel_values=pixels.flatten(0, 1)[:-1])
        return
    tokens = packed.tokenizer(["a", "a b"], padding=True, return_tensors="pt")
    assert tokens["input_ids"].tolist() == [[62, 1, 63, 63], [62, 1, 2, 63]]
    with torch.inference_mode():
        pixels = packed.processor(images, return_tensors="pt").pixel_values.bfloat16()
        args = {"pixel_values": pixels, "input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"]}
        result = packed.model(**args)
        with pytest.raises(ValueError, match="configured number of frames"):
            packed.model(**{**args, "pixel_values": pixels[:, :1]})
        assert result.logits_per_video.shape == (3, 2)
        assert result.logits_per_video.isfinite().all()
        torch.testing.assert_close(result.logits_per_video, loaded.model(**args).logits_per_video, atol=0, rtol=0)
        torch.testing.assert_close(result.logits_per_video, result.logits_per_text.T)
        torch.testing.assert_close(
            packed.model.text_model.final_layernorm.weight, native.text_model.final_layernorm.weight.bfloat16()
        )


def test_frame_messages_stay_inside_each_clip():
    from gptqmodel.models.ports.xclip.modeling import FrameLayer

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10)
        config = XCLIPConfig(vision_config=dict(TINY["vision_config"], num_frames=2)).vision_config
        layer = FrameLayer(config).eval()
        frames = torch.randn(4, 5, 64)
    with torch.inference_mode():
        output = layer(frames)
        torch.testing.assert_close(output[:2], layer(frames[:2]))
        frames[1, 0].neg_()
        changed = layer(frames)
        assert not torch.allclose(output[0], changed[0])
        torch.testing.assert_close(output[2:], changed[2:])


@pytest.mark.parametrize(("attention", "epsilon"), [("eager", 1e-5), ("sdpa", 1e-5), ("eager", 1e-2)])
@torch.inference_mode()
def test_xclip_vision_frame_features(attention, epsilon):
    oracle = pytest.importorskip("transformers")
    options = dict(TINY["vision_config"], num_frames=2, layer_norm_eps=epsilon)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(209)
        reference = oracle.XCLIPVisionModel(oracle.XCLIPVisionConfig(**options)).eval()
        native = XCLIPVisionModel(XCLIPVisionConfig(**options, attn_implementation=attention)).eval()
        pixels = torch.randn(2, 2, 3, 64, 64)
    native.load_state_dict({vision_checkpoint_key("vision_model." + k): v for k, v in reference.state_dict().items()})
    expected = reference(pixels.flatten(0, 1))
    actual = native(pixels)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output)


def test_xclip_vision_interpolated_calibration(tmp_path):
    config = XCLIPVisionConfig(**dict(TINY["vision_config"], num_frames=2))
    XCLIPVisionModel(config).eval().save(tmp_path)
    CLIPImageProcessorPil(size=64, crop_size=64).save(tmp_path)
    quant = GPTQConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), fallback=None,
                       offload=OffloadConfig(enabled=False))
    loaded = GPTQModel.load(tmp_path, quantization=quant, backend=BACKEND.TORCH, hub=HubConfig(offline=True),
                           attn=EagerAttn(), dtypes=DtypeConfig(compute=torch.bfloat16))
    row = {"pixel_values": torch.randn(2, 2, 3, 72, 80), "interpolate_pos_encoding": torch.tensor([True, True])}
    loaded.quantize(CalibrationConfig(dataset=[row], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    assert any(isinstance(layer, BaseQuantLinear) for layer in loaded.model.modules())


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@torch.inference_mode()
def test_xclip_text_matches_reference(attention):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    options = dict(TINY["text_config"], eos_token_id=4)
    reference = oracle.XCLIPTextModel(oracle.XCLIPTextConfig(**options)).eval()
    native = XCLIPTextModel(XCLIPTextConfig(**options, attn_implementation=attention)).eval()
    native.load_state_dict({text_checkpoint_key("text_model." + k): v for k, v in reference.state_dict().items()})
    ids = torch.tensor([[62, 4, 63, 63], [62, 7, 8, 63]])
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]])
    expected = reference(input_ids=ids, attention_mask=mask)
    actual = native(input_ids=ids, attention_mask=mask)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    torch.testing.assert_close(actual.pooler_output, expected.pooler_output)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_xclip_text_only_reload(tmp_path, recipe):
    dense = XCLIPTextModel(XCLIPTextConfig(**TINY["text_config"])).eval().bfloat16()
    state = dense.state_dict()
    state["final_layer_norm.weight"] = state.pop("final_layernorm.weight")
    dense.save(tmp_path / "source", state_dict=state)
    placement = PlacementConfig(device="cpu")
    options = {
        "backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16), "hub": HubConfig(offline=True),
    }
    quant = recipe(bits=4, group_size=16, placement=placement, fallback=None)
    working = GPTQModel.load(tmp_path / "source", quantization=quant, **options)
    generator = torch.Generator().manual_seed(814)
    rows = [{"input_ids": torch.randint(0, 64, (1, 8), generator=generator)} for _ in range(8)]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    working.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=placement, **options)
    assert packed.tokenizer is None
    assert {k for k, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"encoder.layers.0.{path}" for path in TARGETS
    }
    torch.testing.assert_close(packed.model.embeddings.token_embedding.weight, dense.embeddings.token_embedding.weight)
    with torch.inference_mode():
        ids = torch.tensor([[62, 14, 63, 63]])
        actual = packed.model(input_ids=ids)
        torch.testing.assert_close(actual, working.model(input_ids=ids), atol=0, rtol=0)
        torch.testing.assert_close(actual.pooler_output, actual.last_hidden_state[:, 2])
