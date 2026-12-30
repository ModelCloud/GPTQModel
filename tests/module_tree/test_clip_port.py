# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.clip import CLIPQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.clip.configuration_clip import CLIPConfig
from gptqmodel.models.ports.native.clip.image_processing_pil_clip import CLIPImageProcessorPil
from gptqmodel.models.ports.native.clip.modeling_clip import CLIPModel
from gptqmodel.nn_modules.qlinear import BaseQuantLinear

from .owl_fixtures import TARGETS, TINY, write_clip_tokenizer


def test_clip_released_plan():
    # openai/clip-vit-base-patch32 @ c237dc49a33fc61debc9276459120b7eac67e7ef
    config = CLIPConfig.load(Path(__file__).parents[1] / "fixtures/ports/clip")
    with torch.device("meta"):
        model = CLIPModel(config)
    plan = ModulePlan.from_tree(CLIPQModel.module_tree)
    assert len(model.vision_model.encoder.layers) == 12
    for layer in model.vision_model.encoder.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {owner for owner in owners if plan.find(owner).quantize} == TARGETS
        assert owners - TARGETS == {"input_layernorm", "post_attn_layernorm"}


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_clip_image_calibration_and_dual_reload(tmp_path, recipe):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(924)
        native = CLIPModel(CLIPConfig(**TINY)).eval()
    state = native.state_dict()
    for key, alias in (("vision_model.encoder.layers.0.self_attn.q", "vision_model.encoder.layers.0.self_attn.q_proj"),
                       ("text_model.final_layernorm", "text_model.final_layer_norm")):
        state[alias + ".weight"] = state.pop(key + ".weight")
    native.save(tmp_path, state_dict=state)
    CLIPImageProcessorPil(size=64, crop_size=64).save(tmp_path)
    write_clip_tokenizer(tmp_path)
    options = {"dtypes": DtypeConfig(compute=torch.bfloat16), "attn": EagerAttn(),
                   "backend": BACKEND.TORCH, "hub": HubConfig(offline=True)}
    quant = recipe(bits=4, group_size=32, device="cpu", fallback=None, offload_to_disk=recipe is GPTQConfig)
    loaded = GPTQModel.load(tmp_path, quant=quant, **options)
    images = torch.randint(0, 256, (3, 3, 72, 80), dtype=torch.uint8, generator=torch.Generator().manual_seed(9))
    rows = [dict(loaded.processor(image, return_tensors="pt")) for image in images]
    loaded.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    loaded.save(dst)
    packed = GPTQModel.load(dst, device="cpu", **options)
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"vision_model.encoder.layers.{i}.{path}" for i in range(2) for path in TARGETS
    }
    tokens = packed.tokenizer(["a", "a b"], padding=True, return_tensors="pt")
    assert tokens["input_ids"].tolist() == [[62, 1, 63, 63], [62, 1, 2, 63]]
    with torch.inference_mode():
        pixels = packed.processor(images, return_tensors="pt").pixel_values.bfloat16()
        args = {"pixel_values": pixels, "input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"]}
        result = packed.model(**args)
        assert result.logits_per_image.shape == (3, 2)
        assert result.logits_per_image.isfinite().all()
        torch.testing.assert_close(result.logits_per_image, loaded.model(**args).logits_per_image, atol=0, rtol=0)
        torch.testing.assert_close(result.logits_per_image, result.logits_per_text.T)
        torch.testing.assert_close(packed.model.text_model.final_layernorm.weight,
                                   native.text_model.final_layernorm.weight.bfloat16())
