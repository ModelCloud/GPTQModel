# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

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
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.ports.paligemma.modeling import PaliGemmaConfig, PaliGemmaForConditionalGeneration
from gptqmodel.models.ports.paligemma.processing import PaliGemmaProcessor
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.fixture(params=["gemma", "gemma2"])
def model(request):
    text = {"model_type": request.param, "hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "intermediate_size": 64, "num_hidden_layers": 2, "vocab_size": 64}
    if request.param == "gemma2":
        text.update(query_pre_attn_scalar=8, sliding_window=16)
    return PaliGemmaForConditionalGeneration(PaliGemmaConfig(
        image_token_index=61, text_config=text,
        vision_config={"hidden_size": 32, "num_attention_heads": 4, "intermediate_size": 64,
                       "num_hidden_layers": 2, "image_size": 16, "patch_size": 4, "vision_use_head": False},
    )).eval()


def prepared(tmp_path, model, suffix=None):
    write_tiny_tokenizer(tmp_path, vocab_size=64)
    model.config.save(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "size": {"height": 16, "width": 16}, "do_resize": True, "do_rescale": True, "do_normalize": True,
    }))
    processor = PaliGemmaProcessor.load(tmp_path)
    return processor(images=Image.new("RGB", (21, 28), "orange"), text="caption en", suffix=suffix)


@torch.no_grad()
def test_image_prefix_and_cached_generation(tmp_path, model):
    training = prepared(tmp_path, model, suffix="an image")
    assert training.input_ids.eq(61).sum() == 16
    assert training.labels[training.token_type_ids == 0].eq(-100).all()
    assert torch.isfinite(model(**training).loss)
    data = prepared(tmp_path, model)
    steps = {"max_new_tokens": 4, "min_new_tokens": 4, "do_sample": False}
    assert torch.equal(model.generate(**data, **steps), model.generate(**data, use_cache=False, **steps))
    cached = model.generate(**data, **steps)
    before = model(**training, use_cache=False).logits
    model.config.text_config.model_type = "renamed_decoder"
    torch.testing.assert_close(model(**training, use_cache=False).logits, before, atol=0, rtol=0)
    assert torch.equal(cached, model.generate(**data, **steps))
    image = model.get_image_features(data.pixel_values)
    encoded = {k: v for k, v in data.items() if k != "pixel_values"}
    encoded["mm_encoder_outputs"] = {"image": image}
    assert torch.equal(cached, model.generate(**encoded, **steps))
    original = model(**data, use_cache=False).logits
    embedded = {k: v for k, v in data.items() if k != "input_ids"}
    embedded["inputs_embeds"] = model.get_input_embeddings()(data.input_ids)
    torch.testing.assert_close(model(**embedded, use_cache=False).logits, original)
    data.pixel_values.neg_()
    assert not torch.equal(original, model(**data, use_cache=False).logits)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_quantization_reload(tmp_path, model, method):
    data = prepared(tmp_path, model, suffix="an image")
    model.save(tmp_path)
    cfg = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    wrapped = GPTQModel.load(str(tmp_path), quantization=cfg, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.bfloat16))
    wrapped.quantize(CalibrationConfig(dataset=[data], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    wrapped.save(str(dest))
    restored = GPTQModel.load(str(dest), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    m = restored.model
    assert torch.isfinite(m(**data).logits).all()
    for block in m.model.language_model.layers:
        assert sum(hasattr(layer, "qweight") for layer in block.modules()) == 7
    for key, value in model.model.vision_tower.state_dict().items():
        tensor = m.model.vision_tower.state_dict()[key]
        assert torch.equal(tensor, value.to(tensor.dtype))


@torch.no_grad()
@pytest.mark.parametrize("embedded", [False, True])
def test_complete_images_stay_within_prompt(model, embedded):
    pixels = torch.randn(2, 3, 16, 16)
    images = model.get_image_features(pixels)
    assert images.pooler_output.shape[:2] == (2, 16)
    ids = torch.tensor([[61] * 15 + [3, 4], [61] * 17])
    inputs = {"inputs_embeds": model.get_input_embeddings()(ids)} if embedded else {"input_ids": ids}
    with pytest.raises(ValueError, match="complete images"):
        model(**inputs, mm_encoder_outputs={"image": images})
    grouped = torch.tensor([[61] * 32, [3] * 32])
    assert model(input_ids=grouped, pixel_values=pixels).logits.isfinite().all()
