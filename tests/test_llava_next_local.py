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
from gptqmodel.models.ports.llava_next.modeling import LlavaNextConfig, LlavaNextForConditionalGeneration
from gptqmodel.models.ports.llava_next.processing import LlavaNextProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.fixture
def checkpoint(tmp_path):
    config = LlavaNextConfig(
        image_token_index=61, vision_feature_layer=-2,
        vision_config={"model_type": "clip_vision_model", "hidden_size": 32, "intermediate_size": 64,
                       "image_size": 16, "patch_size": 4, "num_hidden_layers": 2, "num_attention_heads": 4},
        text_config={"model_type": "mistral", "hidden_size": 32, "intermediate_size": 64, "vocab_size": 64,
                     "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                     "head_dim": 8, "pad_token_id": 0, "eos_token_id": 2, "sliding_window": None},
        pad_token_id=0,
    )
    model = LlavaNextForConditionalGeneration(config).eval()
    with torch.no_grad():
        model.model.image_newline.copy_(torch.arange(32).float() / 32)
    model.save(tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=61, texts=["describe picture"])
    tokenizer = TokenizersBackend.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
    config.image_token_index = tokenizer.convert_tokens_to_ids("<image>")
    config.save(tmp_path)
    tokenizer.save(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "CLIPImageProcessor",
        "size": {"shortest_edge": 16}, "crop_size": {"height": 16, "width": 16},
    }))
    processor = LlavaNextProcessor.load(tmp_path, config=config, tokenizer=tokenizer)
    return model, processor


@torch.no_grad()
def test_mixed_tiles_and_generation(checkpoint):
    model, processor = checkpoint
    images = [Image.new("RGB", (32, 17), "red"), Image.new("RGB", (11, 37), "blue")]
    batch = processor(["<image> describe", "<image> picture"], images=images, padding=True, padding_side="left")
    out = model.model.get_image_features(batch.pixel_values, image_sizes=batch.image_sizes)
    counts = batch.input_ids.eq(processor.config.image_token_id).sum(-1).tolist()
    assert counts == [52, 76]
    assert [len(x) for x in out.pooler_output] == counts
    torch.testing.assert_close(out.pooler_output[0][-1], model.model.image_newline)
    logits = model(**batch, use_cache=False).logits
    no_pixels = {key: value for key, value in batch.items() if key not in ("pixel_values", "image_sizes")}
    torch.testing.assert_close(model(**no_pixels, mm_encoder_outputs={"image": out}, use_cache=False).logits, logits)
    torch.testing.assert_close(model.generate(**batch, max_new_tokens=3), model.generate(
        **batch, max_new_tokens=3, use_cache=False))
    with pytest.raises(ValueError, match="placeholder"):
        processor("describe", images=images[0])


def test_image_chat_template(checkpoint):
    _, processor = checkpoint
    processor.chat_template = (
        "{% for message in messages %}{% for block in message.content %}"
        "{{ '<image>' if block.type == 'image' else block.text }}"
        "{% endfor %}{% endfor %}"
    )
    image = Image.new("RGB", (12, 23), "green")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": " describe"},
    ]}]
    batch = processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt")
    torch.testing.assert_close(batch, processor("<image> describe", images=image))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_image_quantization_reload(tmp_path, checkpoint, method):
    model, processor = checkpoint
    data = processor("<image> describe picture", images=Image.new("RGB", (39, 15), "orange"))
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    wrapper = GPTQModel.load(str(tmp_path), quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    wrapper.quantize(CalibrationConfig(dataset=[data], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    wrapper.save(str(dest))
    loaded = GPTQModel.load(str(dest), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    prepared = loaded.processor("<image> describe picture", images=Image.new("RGB", (39, 15), "orange"))
    torch.testing.assert_close(prepared, data)
    for layer in loaded.model.model.language_model.layers:
        assert sum(hasattr(part, "qweight") for part in layer.modules()) == 7
    torch.testing.assert_close(loaded.model.model.image_newline, model.model.image_newline.bfloat16())
    assert loaded.generate(**prepared, max_new_tokens=2).shape[1] > prepared.input_ids.shape[1]
