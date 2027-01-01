# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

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
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.video_llama_3 import VideoLlama3QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.models.ports.video_llama_3.checkpoint import checkpoint_key, vision_checkpoint_key
from gptqmodel.models.ports.video_llama_3.configuration import VideoLlama3Config, VideoLlama3VisionConfig
from gptqmodel.models.ports.video_llama_3.modeling import VideoLlama3ForConditionalGeneration
from gptqmodel.models.ports.video_llama_3.vision import VideoLlama3VisionModel
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from tests.tiny_tokenizer import write_tiny_tokenizer


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "video_llama_3"
_DECODER = "model.language_model.layers"
_PROJECTIONS = "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"


def tiny_options(image_id=61, video_id=62, vocab=64):
    return {
        "image_token_id": image_id, "video_token_id": video_id,
        "text_config": {
            "model_type": "qwen2", "vocab_size": vocab, "hidden_size": 64, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 128,
            "tie_word_embeddings": True, "pad_token_id": 0,
        },
        "vision_config": {
            "model_type": "video_llama_3_vision", "hidden_size": 24, "intermediate_size": 48,
            "num_hidden_layers": 2, "num_attention_heads": 3, "patch_size": 4,
        },
    }


def test_released_tensor_inventory_and_plan():
    with torch.device("meta"):
        model = VideoLlama3ForConditionalGeneration(VideoLlama3Config.load(_RELEASE))
    schema = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert schema.pop("lm_head.weight") == schema["model.language_model.token_embedding.weight"]
    assert len(schema) == 778
    assert hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest() == (
        "c7d66b1e9f2f05db86116fc2d8e8e3bca7f52cd921ae0b2d8607b4af97c20104"
    )
    plan = ModulePlan.from_tree(VideoLlama3QModel.module_tree)
    assert len(model.model.language_model.layers) == 28
    for layer in model.model.language_model.layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        dense = {"input_layernorm", "post_attn_layernorm"}
        assert owners == dense | set(_PROJECTIONS)
        assert all(plan.find(name).quantize for name in _PROJECTIONS)
        assert all(not plan.find(name).quantize for name in dense)
    assert VideoLlama3QModel.awq_fold_declarations(None, model.model.language_model.layers[0]) == []


@torch.inference_mode()
@pytest.mark.parametrize("override", ["position_ids", "cu_seqlens"])
def test_precomputed_vision_geometry_and_optional_frame_weights(override):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = dict(tiny_options()["vision_config"], attn_implementation="eager")
    with torch.random.fork_rng():
        torch.manual_seed(81)
        oracle = reference.VideoLlama3VisionModel(reference.VideoLlama3VisionConfig(**options)).eval()
        pixels = torch.randn(16, 48)
    local = VideoLlama3VisionModel(VideoLlama3VisionConfig(**options)).eval()
    local.load_state_dict({vision_checkpoint_key(k): v for k, v in oracle.state_dict().items()})
    args = pixels, torch.tensor([[2, 2, 4]]), torch.tensor([2])
    overrides = {
        "position_ids": torch.cartesian_prod(torch.arange(4), torch.arange(2)).repeat(2, 1),
        "cu_seqlens": torch.tensor([0, 4, 12, 16], dtype=torch.int32),
    }
    kwargs = {override: overrides[override]}
    expected = oracle(*args, **kwargs, output_attentions=True)
    assert not torch.allclose(expected.last_hidden_state, oracle(*args).last_hidden_state)
    recorded = local(*args, **kwargs, output_attentions=True)
    torch.testing.assert_close(recorded.last_hidden_state, expected.last_hidden_state)
    assert len(recorded.attentions) == len(expected.attentions) == 2
    for frames, expected_frames in zip(recorded.attentions, expected.attentions, strict=True):
        torch.testing.assert_close(frames, tuple(expected_frames))
    plain = local(*args, **kwargs, output_attentions=False)
    assert plain.attentions is None
    torch.testing.assert_close(plain.last_hidden_state, recorded.last_hidden_state)
    with pytest.raises(ValueError, match=override):
        local(*args, **{override: overrides[override][1:]})


@torch.inference_mode()
def test_packed_axial_attention_compressed_video_and_cached_prefill():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = tiny_options()
    with torch.random.fork_rng():
        torch.manual_seed(61)
        oracle = reference.VideoLlama3ForConditionalGeneration(
            reference.VideoLlama3Config(**options, attn_implementation="eager"),
        ).eval()
    local = VideoLlama3ForConditionalGeneration(VideoLlama3Config(**options, attn_implementation="eager")).eval()
    translated = {checkpoint_key(key): tensor for key, tensor in oracle.state_dict().items()}
    local.load_state_dict(translated, strict=True)
    assert local.get_input_embeddings().weight is local.lm_head.weight

    media = {
        "pixel_values": torch.linspace(-0.7, 1, 12 * 48).reshape(12, 48),
        "image_grid_thw": torch.tensor([[1, 2, 4], [1, 2, 2]]), "image_merge_sizes": torch.tensor([2, 1]),
        "pixel_values_videos": torch.linspace(0.61, -0.9, 16 * 48).reshape(16, 48),
        "video_grid_thw": torch.tensor([[2, 2, 4]]), "video_merge_sizes": torch.tensor([2]),
        "video_compression_mask": torch.tensor([True, True, False, True]),
    }
    ids = torch.tensor([[0, 8, 61, 61, 62, 62, 62, 4], [6, 61, 61, 61, 61, 7, 9, 3]])
    prompt = {"input_ids": ids, "attention_mask": ids.ne(0).long()}
    result = local(**prompt, **media, use_cache=False)
    expected = oracle(**prompt, **media, use_cache=False)
    torch.testing.assert_close(result.logits, expected.logits, atol=3e-6, rtol=2e-5)
    for modality in ("image", "video"):
        result_features = getattr(result, f"{modality}_outputs")
        expected_features = getattr(expected, f"{modality}_outputs")
        torch.testing.assert_close(result_features.last_hidden_state, expected_features.last_hidden_state)
        torch.testing.assert_close(result_features.pooler_output, expected_features.pooler_output)

    prefill = local(input_ids=ids[:, :-1], attention_mask=prompt["attention_mask"][:, :-1], **media, use_cache=True)
    step = local(input_ids=ids[:, -1:], attention_mask=prompt["attention_mask"], cache=prefill.cache)
    torch.testing.assert_close(result.logits[:, -1:], step.logits, atol=3e-6, rtol=2e-5)
    torch.testing.assert_close(local(**prompt, mm_encoder_outputs={
        "image": result.image_outputs, "video": result.video_outputs,
    }, video_compression_mask=media["video_compression_mask"]).logits, result.logits)
    with pytest.raises(ValueError, match="Video feature count"):
        local(**{**prompt, "input_ids": ids.masked_fill(ids.eq(62), 1)}, **media)

    settings = {"num_beams": 2, "max_new_tokens": 2, "do_sample": False}
    cached = local.generate(**prompt, **media, **settings)
    uncached = local.generate(**prompt, **media, **settings, use_cache=False)
    torch.testing.assert_close(cached, uncached)


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_processor_and_checkpoint_quantized_round_trip(tmp_path, quantizer):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.video_llama_3.processing import (
        VideoLlama3ImageProcessor,
        VideoLlama3Processor,
        VideoLlama3VideoProcessor,
    )

    source = tmp_path / "source"
    source.mkdir()
    write_tiny_tokenizer(source, vocab_size=64, texts=["what changed", "Time 0.0s:", "Time 2.0s:"])
    tokenizer = TokenizersBackend.load(source)
    image_token, video_token = "<|image_pad|>", "<|video_pad|>"
    tokenizer.add_special_tokens({"additional_special_tokens": [image_token, video_token]})
    options = tiny_options(tokenizer.convert_tokens_to_ids(image_token), tokenizer.convert_tokens_to_ids(video_token),
                           len(tokenizer))
    config = VideoLlama3Config(**options)
    image = np.arange(8 * 16 * 3).reshape(8, 16, 3).astype(np.uint8)
    video = np.stack((image, image, image[:, ::-1]))
    args = {"text": f"{video_token} {image_token} what changed", "images": image, "videos": video, "return_tensors": "pt"}
    image_processor = VideoLlama3ImageProcessor(patch_size=4, do_resize=False)
    video_processor = VideoLlama3VideoProcessor(patch_size=4, do_resize=False)
    VideoLlama3Processor(image_processor, tokenizer, video_processor).save(source)

    with torch.random.fork_rng():
        torch.manual_seed(29)
        model = VideoLlama3ForConditionalGeneration(config).eval()
    weights = model.state_dict()
    for native, released in (
        ("model.vision_tower.patch_embedding.weight", "model.vision_model.embeddings.patch_embedding.weight"),
        ("model.vision_tower.layers.0.self_attn.q.weight", "model.vision_model.encoder.layers.0.self_attn.q_proj.weight"),
        (f"{_DECODER}.0.self_attn.k.weight", f"{_DECODER}.0.self_attn.k_proj.weight"),
    ):
        weights[released] = weights.pop(native)
    model.save(source, state_dict=weights, save_original_format=False)

    method = quantizer(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=True), fallback=None)
    load_options = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH, 'hub': HubConfig(offline=True)}
    wrapped = GPTQModel.load(source, quantization=method, **load_options)
    data = wrapped.processor(**args)
    assert data.image_grid_thw.tolist() == [[1, 2, 4]]
    assert data.video_grid_thw.tolist() == [[3, 2, 4]]
    assert data.video_compression_mask.tolist() == [True, True, True, False, True, True]
    assert data.input_ids.eq(options["video_token_id"]).sum().item() == 5
    assert data.input_ids.eq(options["image_token_id"]).sum().item() == 8
    wrapped.quantize(CalibrationConfig(dataset=[dict(data)], min_length=1), backend=BACKEND.TORCH)
    output = tmp_path / "packed"
    wrapped.save(output)
    packed = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), **load_options)
    torch.testing.assert_close(dict(packed.processor(**args)), dict(data))
    assert packed.model.get_input_embeddings().weight is packed.model.lm_head.weight
    assert {name for name, layer in packed.model.named_modules() if isinstance(layer, BaseQuantLinear)} == {
        f"{_DECODER}.{layer}.{part}" for layer in range(2) for part in _PROJECTIONS
    }
    expected = model.model.vision_tower.patch_embedding.weight.bfloat16()
    torch.testing.assert_close(packed.model.model.vision_tower.patch_embedding.weight, expected)
    assert packed.generate(**data, do_sample=False, max_new_tokens=2).shape[-1] > data.input_ids.shape[-1]


def test_video_compression_accepts_unscaled_bytes():
    from gptqmodel.models.ports.video_llama_3.processing import VideoLlama3VideoProcessor

    processor = VideoLlama3VideoProcessor(patch_size=4, do_resize=False, do_rescale=False, do_normalize=False)
    video = torch.full((3, 3, 8, 16), 255, dtype=torch.uint8)
    video[2, :, :, 8:] = 0
    options = {"input_data_format": "channels_first", "do_sample_frames": False, "return_tensors": "pt"}
    packed = processor(videos=video, **options)
    expected = processor(videos=video.float(), **options)
    assert packed.pixel_values_videos.dtype == torch.uint8
    assert packed.video_compression_mask.tolist() == [True, True, True, False, False, True]
    torch.testing.assert_close(packed.video_compression_mask, expected.video_compression_mask)
