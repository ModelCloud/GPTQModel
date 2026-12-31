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
from gptqmodel.models.definitions.llava_next_video import LlavaNextVideoQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.llava_next_video.modeling import (
    LlavaNextVideoConfig,
    LlavaNextVideoForConditionalGeneration,
)
from gptqmodel.models.ports.llava_next_video.processing import LlavaNextVideoProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from tests.tiny_tokenizer import write_tiny_tokenizer


def test_released_tensor_inventory():
    config = LlavaNextVideoConfig(
        text_config={"model_type": "llama", "vocab_size": 32064},
        vision_config={"model_type": "clip_vision_model", "hidden_size": 1024, "intermediate_size": 4096,
                       "image_size": 336, "patch_size": 14, "num_attention_heads": 16, "num_hidden_layers": 24},
    )
    with torch.device("meta"):
        model = LlavaNextVideoForConditionalGeneration(config)
    shapes = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "0b932640eab25a2395ccbab0e40b26fbfc6348b70808c874c932152ec1023be9"
    )
    plan = ModulePlan.from_tree(LlavaNextVideoQModel.module_tree)
    layer = model.model.language_model.layers[0]
    assert {key.rsplit(".", 1)[0] for key in layer.state_dict()} == {
        "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
        "input_layernorm", "post_attn_layernorm", "mlp.gate", "mlp.up", "mlp.down",
    }
    assert not any(plan.find(key.rsplit(".", 1)[0]) is None for key in layer.state_dict())
    assert plan.find("self_attn.q.extra") is None


@pytest.fixture
def checkpoint(tmp_path):
    config = LlavaNextVideoConfig(
        image_token_index=60, video_token_index=61, spatial_pool_mode="conv",
        vision_config={"model_type": "clip_vision_model", "hidden_size": 32, "intermediate_size": 64,
                       "image_size": 28, "patch_size": 4, "num_hidden_layers": 2, "num_attention_heads": 4},
        text_config={"model_type": "llama", "hidden_size": 32, "intermediate_size": 64, "vocab_size": 64,
                     "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                     "pad_token_id": 0, "eos_token_id": 2, "head_dim": 8},
        pad_token_id=0,
    )
    write_tiny_tokenizer(tmp_path, vocab_size=60, texts=["describe this image"])
    tokenizer = TokenizersBackend.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>", "<video>"]})
    config.image_token_id = tokenizer.convert_tokens_to_ids("<image>")
    config.video_token_id = tokenizer.convert_tokens_to_ids("<video>")
    with torch.random.fork_rng():
        torch.manual_seed(19)
        model = LlavaNextVideoForConditionalGeneration(config).eval()
        with torch.no_grad():
            model.model.image_newline.copy_(torch.linspace(-0.3, 0.7, 32))
            model.model.video_pool.weight.normal_(std=0.033)
    # Give the loader a convolution under its released slot name.
    state = {name.replace("model.video_pool.", "model.vision_resampler.pool."): value
             for name, value in model.state_dict().items()}
    model.save(tmp_path, state_dict=state)
    tokenizer.save(tmp_path)
    (tmp_path / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "CLIPImageProcessor",
        "size": {"shortest_edge": 28}, "crop_size": {"height": 28, "width": 28},
    }))
    return model, LlavaNextVideoProcessor.load(tmp_path)


def video():
    return np.random.default_rng(119).integers(0, 255, size=(2, 21, 29, 3), dtype=np.uint8)


@torch.no_grad()
def test_mixed_prefill_matches_cached_generation(checkpoint):
    model, processor = checkpoint
    canvas = Image.new("RGB", (19, 30), "red")
    batch = processor(["<image><video> describe", "<image> describe"],
                      images=[canvas, canvas], videos=video(), padding=True, padding_side="left")
    assert batch.input_ids.eq(processor.config.video_token_id).sum(1).tolist() == [18, 0]
    image = model.get_image_features(batch.pixel_values, batch.image_sizes)
    clip = model.get_video_features(batch.pixel_values_videos)
    assert clip.pooler_output.shape == (1, 18, 32)
    assert all(len(features) == count for features, count in zip(
        image.pooler_output, batch.input_ids.eq(processor.config.image_token_id).sum(1), strict=True))
    prepared = {k: batch[k] for k in ("input_ids", "attention_mask")}
    logits = model(**batch, use_cache=False).logits
    torch.testing.assert_close(model(**prepared, mm_encoder_outputs={"image": image, "video": clip},
                                    use_cache=False).logits, logits)
    suppress = [processor.config.image_token_id, processor.config.video_token_id]
    torch.testing.assert_close(model.generate(**batch, max_new_tokens=3, suppress_tokens=suppress),
                               model.generate(**batch, max_new_tokens=3, suppress_tokens=suppress, use_cache=False))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_multimodal_quantization_reload(tmp_path, checkpoint, method):
    initial, processor = checkpoint
    picture = Image.new("RGB", (107, 49), "orange")
    data = processor("<image><video> describe this image", images=picture, videos=video())
    config = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    wrapper = GPTQModel.load(str(tmp_path), quantization=config, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    wrapper.quantize(CalibrationConfig(dataset=[data], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    wrapper.save(str(dest))
    loaded = GPTQModel.load(str(dest), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    prepared = loaded.processor("<image><video> describe this image", images=picture, videos=video())
    torch.testing.assert_close(prepared, data)
    for layer in loaded.model.model.language_model.layers:
        assert sum(hasattr(part, "qweight") for part in layer.modules()) == 7
    torch.testing.assert_close(loaded.model.model.video_pool.weight, initial.model.video_pool.weight.bfloat16())
    assert loaded.generate(**prepared, max_new_tokens=2).shape[1] > prepared.input_ids.shape[1]


@pytest.mark.parametrize("keep", [0, 2])
def test_aligned_loss_and_accumulation_count(checkpoint, keep):
    model, _ = checkpoint
    ids = torch.tensor([[1, 4, 5, 2]])
    targets = torch.tensor([[4, 5, 2, -100]])[:, -keep:]
    output = model(ids, labels=ids, shift_labels=targets, logits_to_keep=keep, num_items_in_batch=6)
    expected = torch.nn.functional.cross_entropy(output.logits.transpose(1, 2), targets, reduction="sum") / 6
    torch.testing.assert_close(output.loss, expected)
