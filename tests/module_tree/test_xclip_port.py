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
from gptqmodel.models.definitions.xclip import XCLIPQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.clip.image_processing_pil_clip import CLIPImageProcessorPil
from gptqmodel.models.ports.xclip.modeling import XCLIPConfig, XCLIPModel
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
def test_xclip_video_calibration_and_dual_reload(tmp_path, recipe):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(924)
        vision = dict(
            TINY["vision_config"],
            num_frames=2,
            mit_num_attention_heads=4,
            mit_num_hidden_layers=1,
            mit_intermediate_size=64,
        )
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
    state = native.state_dict()
    for key, alias in (
        ("vision_model.encoder.layers.0.self_attn.q", "vision_model.encoder.layers.0.self_attn.q_proj"),
        ("text_model.final_layernorm", "text_model.final_layer_norm"),
    ):
        state[alias + ".weight"] = state.pop(key + ".weight")
    native.save(tmp_path, state_dict=state)
    CLIPImageProcessorPil(size=64, crop_size=64).save(tmp_path)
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
        f"vision_model.encoder.layers.{i}.{path}" for i in range(2) for path in TARGETS
    }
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
