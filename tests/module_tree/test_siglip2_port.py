# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models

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
from gptqmodel.models.definitions.siglip import checkpoint_key
from gptqmodel.models.ports.native.siglip2.configuration_siglip2 import Siglip2Config
from gptqmodel.models.ports.native.siglip2.modeling_siglip2 import Siglip2ForImageClassification, Siglip2Model
from gptqmodel.nn_modules.qlinear import BaseQuantLinear


def test_siglip2_release():
    # google/siglip2-base-patch16-naflex at b53b807d3a2d5e2b3911292f2d69e5341cdc064c
    config = Siglip2Config.load(Path(__file__).parents[1] / "fixtures/ports/siglip2")
    with torch.device("meta"):
        state = Siglip2Model(config).state_dict()
    released = {}
    fields = {"input_layernorm": "layer_norm1", "post_attn_layernorm": "layer_norm2",
              "up": "fc1", "down": "fc2", "out": "out_proj", "q": "q_proj", "k": "k_proj", "v": "v_proj"}
    for owner, tensor in state.items():
        parts = owner.replace(".head.self_attn.", ".head.attention.").split(".")
        if owner.startswith("vision_model.final_layernorm."):
            parts[1] = "post_layernorm"
        elif owner.startswith("text_model.final_layernorm."):
            parts[1] = "final_layer_norm"
        if len(parts) > 1:
            parts[-2] = fields.get(parts[-2], parts[-2])
        key = ".".join(parts)
        assert checkpoint_key(key) == owner
        released[key] = list(tensor.shape)
    assert hashlib.sha256(json.dumps(released, sort_keys=True).encode()).hexdigest() == (
        "3d95272b7dc9d9dfb7e021a9c947a532bc87dd2f1f20e4137756b2baa173202a"
    )


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("task", ["paired", "vision", "classification"])
def test_siglip2_naflex_reload(tmp_path, recipe, task):
    standalone = task == "vision"
    tower = {"hidden_size": 32, "num_hidden_layers": 1, "intermediate_size": 64, "num_attention_heads": 4}
    config = Siglip2Config(text_config=dict(tower, vocab_size=64), vision_config=dict(tower, num_patches=16, patch_size=4))
    model_type = Siglip2ForImageClassification if task == "classification" else Siglip2Model
    dense = model_type(config).eval().bfloat16()
    (dense.vision_model if standalone else dense).save(tmp_path)
    if task == "paired":
        vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "a": 4}
        Tokenizer(models.BPE(vocab, [], unk_token="<unk>")).save(str(tmp_path / "tokenizer.json"))
        (tmp_path / "tokenizer_config.json").write_text(json.dumps({
            "tokenizer_class": "GemmaTokenizer", "pad_token": "<pad>", "padding_side": "right",
        }))
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "patch_size": 4, "max_num_patches": 16, "image_processor_type": "Siglip2ImageProcessorFast",
    }))
    options = {"hub": HubConfig(offline=True), "backend": BACKEND.TORCH, "attn": EagerAttn(),
                   "dtypes": DtypeConfig(compute=torch.bfloat16)}
    quant = recipe(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=False))
    working = GPTQModel.load(tmp_path, quantization=quant, **options)
    rows = [{"pixel_values": torch.randn(1, 16, 48), "spatial_shapes": torch.tensor([[h, w]]),
                 "pixel_attention_mask": (torch.arange(16)[None] < h*w).long()} for h, w in [(3, 5), (4, 3)]]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    working.save(tmp_path / "packed")
    packed = GPTQModel.load(tmp_path / "packed", placement=PlacementConfig(device="cpu"), **options)
    if standalone:
        assert packed.processor.max_num_patches == 16
        assert packed.processor.patch_size == 4
    if task == "paired":
        assert packed.processor(text=["a"], return_tensors="pt").input_ids[0, -1].item() == 0
    targets = {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)}
    prefix = "" if standalone else "vision_model."
    assert targets == {prefix + "encoder.layers.0." + leaf for leaf in
                       ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down")}
    with torch.inference_mode():
        inputs = {k: torch.cat([row[k] for row in rows]) for k in rows[0]}
        inputs["pixel_values"] = inputs["pixel_values"].bfloat16()
        if standalone:
            after = packed.model(**inputs)
            before = working.model(**inputs)
            assert after.last_hidden_state.shape == (2, 16, 32)
            assert after.pooler_output.shape == (2, 32)
            for key in ("last_hidden_state", "pooler_output"):
                assert after[key].isfinite().all()
                torch.testing.assert_close(after[key], before[key], rtol=0, atol=0)
            return
        if task == "classification":
            assert packed.tokenizer is None
            assert packed.processor.max_num_patches == 16
            torch.testing.assert_close(packed.model.classifier.weight, dense.classifier.weight)
            hidden = packed.model.vision_model(**inputs).last_hidden_state
            pooled = torch.stack([hidden[0, :15].sum(0) / 15, hidden[1, :12].sum(0) / 12])
            logits = packed.model(**inputs).logits
            assert logits.shape == (2, 2) and logits.isfinite().all()
            torch.testing.assert_close(logits, packed.model.classifier(pooled), atol=0, rtol=0)
            torch.testing.assert_close(logits, working.model(**inputs).logits, atol=0, rtol=0)
            return
        inputs["input_ids"] = torch.tensor([[4, 1, 0]])
        y = packed.model(**inputs).logits_per_image
        assert y.shape == (2, 1) and y.isfinite().all()
        torch.testing.assert_close(y, working.model(**inputs).logits_per_image, rtol=0, atol=0)


@torch.inference_mode()
def test_siglip2_rejects_fully_masked_images():
    from gptqmodel.models.ports.native.siglip2.configuration_siglip2 import Siglip2VisionConfig
    from gptqmodel.models.ports.native.siglip2.modeling_siglip2 import Siglip2VisionModel

    model = Siglip2VisionModel(Siglip2VisionConfig(
        hidden_size=32, num_hidden_layers=1, intermediate_size=64, num_attention_heads=4, num_patches=16, patch_size=4,
    )).eval()
    pixels = torch.randn(2, 16, 48)
    shapes = torch.tensor([[3, 4], [4, 3]])
    mask = (torch.arange(16)[None] < 12).repeat(2, 1)
    assert model(pixels, mask, shapes).pooler_output.isfinite().all()
    with pytest.raises(ValueError, match="one mask entry"):
        model(pixels, mask[:1], shapes)
    mask[1].zero_()
    with pytest.raises(ValueError, match="one unmasked patch"):
        model(pixels, mask, shapes)
