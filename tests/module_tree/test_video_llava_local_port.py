# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import numpy as np
import pytest
import torch

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    ModelConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.video_llava import VideoLlavaQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.models.ports.video_llava.configuration import VideoLlavaConfig
from gptqmodel.models.ports.video_llava.modeling import VideoLlavaForConditionalGeneration
from tests.tiny_tokenizer import write_tiny_tokenizer


def test_released_checkpoint_geometry_and_decoder_plan():
    config = ModelConfig.build("video_llava", text_config={"vocab_size": 32064})
    assert config.vision_config.image_size == 224
    with torch.device("meta"):
        model = VideoLlavaForConditionalGeneration(config)
    assert model.model.vision_tower is not model.model.video_tower
    shapes = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert hashlib.sha256(json.dumps(shapes, sort_keys=True).encode()).hexdigest() == (
        "879972c6496099400e25070fbd02f53471d047464ac4954b95393a231d3597e5"
    )
    plan = ModulePlan.from_tree(VideoLlavaQModel.module_tree)
    layer = model.model.language_model.layers[0]
    owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
    dense = {"input_layernorm", "post_attn_layernorm"}
    packed = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}
    assert owners == dense | packed
    assert all(plan.find(name).quantize for name in packed)
    assert all(not plan.find(name).quantize for name in dense)
    assert plan.find("self_attn.q.extra") is None


@pytest.fixture
def checkpoint(tmp_path):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.native.clip.image_processing_pil_clip import CLIPImageProcessorPil
    from gptqmodel.models.ports.video_llava.processing import VideoLlavaProcessor, VideoLlavaVideoProcessor

    write_tiny_tokenizer(tmp_path, vocab_size=64, texts=["what is moving"])
    tokenizer = TokenizersBackend.load(tmp_path)
    tokenizer.add_special_tokens({"additional_special_tokens": ["<image>", "<video>"]})
    config = VideoLlavaConfig(
        vision_feature_layer=[-1, 0],
        vision_config={
            "model_type": "clip_vision_model", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "patch_size": 4, "image_size": 16,
        },
        text_config={
            "model_type": "llama", "vocab_size": len(tokenizer), "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 128,
            "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id,
        },
        image_token_index=tokenizer.convert_tokens_to_ids("<image>"),
        video_token_index=tokenizer.convert_tokens_to_ids("<video>"),
    )
    image_processor = CLIPImageProcessorPil(size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16})
    video_processor = VideoLlavaVideoProcessor(size={"shortest_edge": 16}, crop_size={"height": 16, "width": 16})
    VideoLlavaProcessor(image_processor, video_processor, tokenizer, patch_size=4).save(tmp_path)
    with torch.random.fork_rng():
        torch.manual_seed(129)
        model = VideoLlavaForConditionalGeneration(config).eval()
    weights = dict(model.state_dict())
    for runtime, release in (
        ("model.video_tower.embeddings.class_embedding", "video_tower.vision_model.embeddings.class_embedding"),
        ("model.vision_tower.embeddings.class_embedding", "image_tower.vision_model.embeddings.class_embedding"),
        ("model.vision_tower.encoder.layers.0.self_attn.k.weight", "model.image_tower.encoder.layers.0.self_attn.k_proj.weight"),
        ("model.video_tower.encoder.layers.0.self_attn.q.weight", "video_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight"),
    ):
        weights[release] = weights.pop(runtime)
    model.save(tmp_path, state_dict=weights)
    return model


def media_prompt():
    image = np.arange(21 * 26 * 3).reshape(21, 26, 3).astype(np.uint8)
    return {"images": image, "videos": np.stack((image, image[:, ::-1])), "text": "<video> <image> what is moving",
            "return_tensors": "pt"}


@torch.no_grad()
def test_mixed_slots_match_separate_towers_and_keep_per_frame_class_tokens(tmp_path, checkpoint):
    wrapped = GPTQModel.load(tmp_path, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32), backend=BACKEND.TORCH)
    assert isinstance(wrapped, VideoLlavaQModel)
    batch = wrapped.processor(**media_prompt())
    model = wrapped.model
    image_slots = batch.input_ids.eq(model.config.image_token_id)
    video_slots = batch.input_ids.eq(model.config.video_token_id)
    assert image_slots.sum().item() == 16
    assert video_slots.sum().item() == 34

    source = checkpoint.model
    image_states = source.vision_tower(batch.pixel_values, output_hidden_states=True).hidden_states
    video_states = source.video_tower(batch.pixel_values_videos.flatten(0, 1), output_hidden_states=True).hidden_states
    image = source.multi_modal_projector(torch.cat([image_states[-1][:, 1:], image_states[0][:, 1:]], dim=-1))
    video = source.multi_modal_projector(torch.cat([video_states[-1], video_states[0]], dim=-1))
    result = model(**batch, use_cache=False)
    torch.testing.assert_close(torch.stack(result.image_outputs.pooler_output), image)
    torch.testing.assert_close(result.video_outputs.pooler_output, video)
    embeddings = source.get_input_embeddings()(batch.input_ids)
    embeddings[image_slots] = image.flatten(0, 1)
    embeddings[video_slots] = video.flatten(0, 1)
    expected = checkpoint(inputs_embeds=embeddings, attention_mask=batch.attention_mask, use_cache=False)
    torch.testing.assert_close(result.logits, expected.logits)
    cached = model.generate(**batch, max_new_tokens=3, do_sample=False, suppress_tokens=[2])
    torch.testing.assert_close(cached, model.generate(
        **batch, max_new_tokens=3, use_cache=False, do_sample=False, suppress_tokens=[2],
    ))


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_packed_mixed_media_processor_round_trip(tmp_path, checkpoint, method):
    quantizer = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig))
    if method is AWQConfig:
        quantizer.fallback = None
    wrapper = GPTQModel.load(tmp_path, quantization=quantizer, dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    calibration = wrapper.processor(**media_prompt())
    wrapper.quantize(CalibrationConfig(dataset=[calibration], batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    wrapper.save(dst=dest)
    reloaded = GPTQModel.load(src=dest, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    data = reloaded.processor(**media_prompt())
    for name, value in calibration.items():
        torch.testing.assert_close(data[name], value)
    for layer in reloaded.model.model.language_model.layers:
        assert sum(hasattr(module, "qweight") for module in layer.modules()) == 7
    for name in ("vision_tower", "video_tower"):
        expected = checkpoint.model.get_submodule(name).embeddings.class_embedding.bfloat16()
        torch.testing.assert_close(reloaded.model.model.get_submodule(name).embeddings.class_embedding, expected)
    generated = reloaded.generate(**data, max_new_tokens=2, do_sample=False)
    assert generated.shape[-1] > data.input_ids.shape[-1]
