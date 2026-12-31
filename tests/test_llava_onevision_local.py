# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import numpy as np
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
from gptqmodel.models.ports.llava_onevision.modeling import (
    LlavaOnevisionConfig,
    LlavaOnevisionForConditionalGeneration,
)
from gptqmodel.models.ports.llava_onevision.processing import LlavaOnevisionProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


@pytest.fixture
def checkpoint(tmp_path):
    config = LlavaOnevisionConfig(
        image_token_index=60, video_token_index=61, vision_feature_select_strategy="full",
        vision_config={"model_type": "siglip_vision_model", "hidden_size": 32, "intermediate_size": 64,
                       "image_size": 28, "patch_size": 4, "num_hidden_layers": 2, "num_attention_heads": 4,
                       "vision_use_head": False},
        text_config={"model_type": "qwen2", "hidden_size": 32, "intermediate_size": 64, "vocab_size": 64,
                     "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                     "pad_token_id": 0, "eos_token_id": 2},
        pad_token_id=0,
    )
    write_tiny_tokenizer(tmp_path, vocab_size=60, texts=["describe this image"])
    tokenizer = TokenizersBackend.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>", "<video>"]})
    config.image_token_id = tokenizer.convert_tokens_to_ids("<image>")
    config.video_token_id = tokenizer.convert_tokens_to_ids("<video>")
    model = LlavaOnevisionForConditionalGeneration(config).eval()
    with torch.no_grad():
        model.model.image_newline.copy_(torch.linspace(-0.3, 0.7, steps=32))
    model.save(tmp_path)
    tokenizer.save(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "CLIPImageProcessor",
        "size": {"shortest_edge": 28}, "crop_size": {"height": 28, "width": 28},
        "image_mean": [0.5] * 3, "image_std": [0.5] * 3,
    }))
    return model, LlavaOnevisionProcessor.load(tmp_path)


def video():
    return np.random.default_rng(119).integers(0, 255, size=(2, 21, 29, 3), dtype=np.uint8)


def test_released_onevision_tensor_inventory():
    config = LlavaOnevisionConfig(
        vision_config={"model_type": "siglip_vision_model", "image_size": 384, "patch_size": 14,
                       "hidden_size": 1152, "intermediate_size": 4304, "num_attention_heads": 16,
                       "num_hidden_layers": 26, "vision_use_head": False},
        text_config={"model_type": "qwen2", "vocab_size": 152000, "hidden_size": 896,
                     "intermediate_size": 4864, "num_hidden_layers": 24, "num_attention_heads": 14,
                     "num_key_value_heads": 2, "tie_word_embeddings": True},
    )
    with torch.device("meta"):
        model = LlavaOnevisionForConditionalGeneration(config)
    # The pinned OneVision 0.5B release omits the tied language head.
    shapes = {name: tuple(value.shape) for name, value in model.state_dict().items() if name != "lm_head.weight"}
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "7a425ebbd1f680ad03569587b60118c7c965e0e4103ca42837a80ef2ff7e6c99"
    )


@torch.no_grad()
def test_image_video_packing_and_cache(checkpoint):
    model, processor = checkpoint
    tall = Image.new("RGB", (19, 30), "red")
    wide = Image.new("RGB", (100, 49), "blue")
    batch = processor(["<image><video> describe", "<image><image> describe"], images=[[tall], [wide, tall]],
                      videos=video(), padding=True, padding_side="left")
    ids = batch.input_ids
    img_counts = ids.eq(processor.config.image_token_id).sum(1).tolist()
    vid_counts = ids.eq(processor.config.video_token_id).sum(1).tolist()
    assert img_counts == [145, 100]
    assert vid_counts == [33, 0]
    image = model.get_image_features(batch.pixel_values, batch.image_sizes, batch.batch_num_images)
    media = model.get_video_features(batch.pixel_values_videos)
    assert [len(y) for y in image.pooler_output] == [145, 50, 50]
    assert media.pooler_output.shape == (1, 33, 32)
    torch.testing.assert_close(media.pooler_output[0, -1], model.model.image_newline)
    torch.testing.assert_close(image.pooler_output[-1][-1], model.model.image_newline)
    prepared = {k: batch[k] for k in ("input_ids", "attention_mask")}
    logits = model(**batch, use_cache=False).logits
    torch.testing.assert_close(model(**prepared, mm_encoder_outputs={"image": image, "video": media},
                                    use_cache=False).logits, logits)
    torch.testing.assert_close(model.generate(**batch, max_new_tokens=3),
                               model.generate(**batch, max_new_tokens=3, use_cache=False))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_multimodal_quantization_reload(tmp_path, checkpoint, method):
    initial, processor = checkpoint
    picture = Image.new("RGB", (107, 49), "orange")
    data = processor("<image><video> describe this image", images=picture, videos=video())
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(tmp_path), quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    model.quantize(CalibrationConfig(dataset=[data], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    model.save(str(dest))
    loaded = GPTQModel.load(str(dest), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    prepared = loaded.processor("<image><video> describe this image", images=picture, videos=video())
    torch.testing.assert_close(prepared, data)
    for layer in loaded.model.model.language_model.layers:
        assert sum(hasattr(part, "qweight") for part in layer.modules()) == 7
    torch.testing.assert_close(loaded.model.model.image_newline, initial.model.image_newline.bfloat16())
    assert loaded.generate(**prepared, max_new_tokens=2).shape[1] > prepared.input_ids.shape[1]
