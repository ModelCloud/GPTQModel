# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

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
from gptqmodel.models.definitions.owlv2 import Owlv2DualQModel
from gptqmodel.models.definitions.owlvit import OwlViTDualQModel
from gptqmodel.models.ports.owlv2.modeling import Owlv2Model
from gptqmodel.models.ports.owlv2.processing import Owlv2ImageProcessor
from gptqmodel.models.ports.owlvit.modeling import OwlViTModel
from gptqmodel.models.ports.owlvit.processing import OwlViTImageProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear

from .owl_fixtures import TARGETS, TINY, write_clip_tokenizer


def inputs():
    ids = torch.tensor([[62, 3, 63, 0], [62, 12, 3, 63]])
    pixels = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(555))
    return {"input_ids": ids, "attention_mask": ids.ne(0).long(), "pixel_values": pixels}


@pytest.mark.parametrize("model_cls", [OwlViTModel, Owlv2Model])
@pytest.mark.parametrize("attention", ["eager", "sdpa"])
@torch.inference_mode()
def test_owlvit_dual_reference(model_cls, attention):
    hf = pytest.importorskip("transformers", minversion="5.26.0")
    config = {**TINY, "projection_dim": 16, "attn_implementation": "eager"}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(34)
        oracle = getattr(hf, model_cls.__name__)(getattr(hf, model_cls.config_class.__name__)(**config)).eval()
        model = model_cls(model_cls.config_class(**{**config, "attn_implementation": attention})).eval()
    model.load_state_dict(model._normalize_checkpoint_state_dict(oracle.state_dict()), strict=True)
    actual = model(**inputs(), return_loss=True)
    expected = oracle(**inputs(), return_loss=True)
    for key in ("logits_per_image", "logits_per_text", "image_embeds", "text_embeds", "loss"):
        torch.testing.assert_close(actual[key], expected[key])
    for key in ("vision_model_output", "text_model_output"):
        torch.testing.assert_close(actual[key].pooler_output, expected[key].pooler_output)


@pytest.mark.parametrize("model_cls, wrapper, processor", [
    (OwlViTModel, OwlViTDualQModel, OwlViTImageProcessor),
    (Owlv2Model, Owlv2DualQModel, Owlv2ImageProcessor),
])
@pytest.mark.parametrize("method", [AWQConfig, GPTQConfig])
def test_owlvit_dual_reload(tmp_path, method, model_cls, wrapper, processor):
    source = tmp_path / "source"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(34)
        model = model_cls(model_cls.config_class(**TINY))
    model.save(source)
    processor(size={"height": 64, "width": 64}).save(source)
    write_clip_tokenizer(source)
    cpu = PlacementConfig(device="cpu")
    options = {"hub": HubConfig(offline=True), "dtypes": DtypeConfig(compute=torch.bfloat16),
               "backend": BACKEND.TORCH, "attn": EagerAttn()}
    recipe = method(bits=4, group_size=32, placement=cpu, fallback=None)
    loaded = GPTQModel.load(source, quantization=recipe, **options)
    assert type(loaded) is wrapper
    assert loaded.awq_fold_declarations(loaded.model.vision_model.encoder.layers[0]) == []
    batch = inputs()
    rows = [{"pixel_values": image} for image in batch["pixel_values"].split(1)]
    loaded.quantize(CalibrationConfig(dataset=rows, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    loaded.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=cpu, **options)
    assert type(packed.model) is model_cls
    assert {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)} == {
        f"vision_model.encoder.layers.{i}.{path}" for i in range(2) for path in TARGETS
    }
    batch["pixel_values"] = batch["pixel_values"][:1].bfloat16()
    with torch.inference_mode():
        before, after = loaded(**batch), packed(**batch)
        assert after.logits_per_image.shape == (1, 2)
        for key in ("logits_per_image", "text_embeds", "image_embeds"):
            torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
