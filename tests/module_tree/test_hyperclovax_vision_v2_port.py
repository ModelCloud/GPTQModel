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
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.hyperclovax_vision_v2 import HyperCLOVAXVisionV2QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.hyperclovax_vision_v2.checkpoint import checkpoint_key
from gptqmodel.models.ports.hyperclovax_vision_v2.configuration import HyperCLOVAXVisionV2Config
from gptqmodel.models.ports.hyperclovax_vision_v2.modeling import HyperCLOVAXVisionV2ForConditionalGeneration
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from tests.tiny_tokenizer import write_tiny_tokenizer


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "hyperclovax_vision_v2"
_DECODER = "model.language_model.layers"
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"}


def tiny_options(image_id=61, video_id=62, vocab=64):
    return {
        "image_token_id": image_id, "video_token_id": video_id, "eos_token_id": 1, "pad_token_id": 0,
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "hyperclovax", "vocab_size": vocab, "pad_token_id": 0, "hidden_size": 64,
            "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "max_position_embeddings": 128, "tie_word_embeddings": False, "use_post_norm": False,
        },
        "vision_config": {
            "model_type": "qwen2_5_vl_vision", "depth": 2, "hidden_size": 32, "intermediate_size": 48,
            "out_hidden_size": 48, "num_heads": 4, "window_size": 8, "patch_size": 2,
            "temporal_patch_size": 2, "spatial_merge_size": 2, "fullatt_block_indexes": [1],
        },
    }


def test_released_tensor_inventory_and_quantization_plan():
    config = HyperCLOVAXVisionV2Config.load(_RELEASE)
    with torch.device("meta"):
        model = HyperCLOVAXVisionV2ForConditionalGeneration(config)
    owners = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}
    assert len(owners) == 1043
    # Keep the original reference digest across the runtime norm rename.
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

    reference = {k.replace(".post_attn_layernorm.", ".post_attention_layernorm."): shape
                 for k, shape in owners.items()}
    for name, shape in reference.items():
        if ".post_attention_layernorm." in name:
            assert owners[canonicalize_checkpoint_leaf(name)] == shape
    assert hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest() == "2cd7d0807aea6c13f9edab9223631fab5abeccc03d6a6de0c93c63888cfb2086"
    assert {checkpoint_key(name) for name in owners} == owners.keys()
    assert model.lm_head.weight is not model.get_input_embeddings().weight
    plan = ModulePlan.from_tree(HyperCLOVAXVisionV2QModel.module_tree)
    assert len(model.model.language_model.layers) == 72
    for layer in model.model.language_model.layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in paths if plan.find(name).quantize} == _PROJECTIONS
        assert paths - _PROJECTIONS == {"input_layernorm", "post_attn_layernorm"}
    assert HyperCLOVAXVisionV2QModel.awq_fold_declarations(None, model.model.language_model.layers[0]) == []


@torch.inference_mode()
def test_image_video_and_cached_generation_match_reference():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    options = tiny_options()
    with torch.random.fork_rng():
        torch.manual_seed(913)
        oracle = reference.HyperCLOVAXVisionV2ForConditionalGeneration(
            reference.HyperCLOVAXVisionV2Config(**options, attn_implementation="eager"),
        ).eval()
    model = HyperCLOVAXVisionV2ForConditionalGeneration(
        HyperCLOVAXVisionV2Config(**options, attn_implementation="eager"),
    ).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in oracle.state_dict().items()}, strict=True)

    ids = torch.tensor([[0, 3] + [61] * 8 + [62] * 4 + [4, 5], [0] * 11 + [4, 61, 61, 7, 8]])
    image = {
        "pixel_values": torch.linspace(-1, 1, 40 * 24).view(40, 24),
        "image_grid_thw": torch.tensor([[1, 4, 8], [1, 2, 4]]),
    }
    video = {
        "pixel_values_videos": torch.linspace(1, -1, 16 * 24).view(16, 24),
        "video_grid_thw": torch.tensor([[2, 2, 4]]),
    }
    inputs = {"input_ids": ids, "attention_mask": ids.ne(0), **image, **video}
    actual = model(**inputs, use_cache=False)
    expected = oracle(**inputs, use_cache=False)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.image_outputs.pooler_output, expected.image_outputs.pooler_output)
    torch.testing.assert_close(actual.video_outputs.pooler_output, oracle.get_video_features(**video).pooler_output)

    prefill = model(**{**inputs, "input_ids": ids[:, :-1], "attention_mask": ids[:, :-1].ne(0)}, use_cache=True)
    step = model(input_ids=ids[:, -1:], attention_mask=ids.ne(0), cache=prefill.cache)
    torch.testing.assert_close(step.logits, actual.logits[:, -1:], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(
        model(input_ids=ids, attention_mask=ids.ne(0), mm_encoder_outputs={
            "image": actual.image_outputs, "video": actual.video_outputs,
        }).logits,
        actual.logits,
    )
    greedy = {"max_new_tokens": 3, "do_sample": False}
    assert torch.equal(model.generate(**inputs, **greedy), model.generate(**inputs, **greedy, use_cache=False))
    assert torch.equal(model.generate(**inputs, **greedy), oracle.generate(**inputs, **greedy))
    with pytest.raises(ValueError, match="video placeholder count"):
        model(**{**inputs, "input_ids": ids.masked_fill(ids.eq(62), 5)})


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_native_processor_and_packed_reload(tmp_path, method):
    pytest.importorskip("torchvision")
    from gptqmodel.models.ports.hyperclovax_vision_v2.processing import HyperCLOVAXVisionV2Processor
    from gptqmodel.models.ports.native.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
    from gptqmodel.models.ports.native.qwen2_vl.video_processing_qwen2_vl import Qwen2VLVideoProcessor
    from gptqmodel.models.ports.runtime import TokenizersBackend

    source = tmp_path / "source"
    source.mkdir()
    write_tiny_tokenizer(source, vocab_size=64, texts=["what changed", "Duration 2.0", "Duration 1.0"])
    tokenizer = TokenizersBackend.load(source)
    image_token, video_token = "<|image_pad|>", "<|video_pad|>"
    tokenizer.add_special_tokens({"additional_special_tokens": [image_token, video_token]})
    config = HyperCLOVAXVisionV2Config(**tiny_options(
        tokenizer.convert_tokens_to_ids(image_token), tokenizer.convert_tokens_to_ids(video_token), len(tokenizer),
    ))
    vision_options = {"patch_size": 2, "temporal_patch_size": 2, "merge_size": 2, "do_resize": False}
    processor = HyperCLOVAXVisionV2Processor(
        Qwen2VLImageProcessor(**vision_options), tokenizer, Qwen2VLVideoProcessor(**vision_options),
    )
    text = "Duration <|video_duration|>"
    assert processor(text=text).input_ids == tokenizer([text]).input_ids
    processor.save(source)
    with torch.random.fork_rng():
        torch.manual_seed(41)
        model = HyperCLOVAXVisionV2ForConditionalGeneration(config).to(torch.bfloat16).eval()
    state = model.state_dict()
    for native, released in (
        ("lm_head.weight", "model.language_model.lm_head.weight"),
        ("model.vision_tower.blocks.0.self_attn.fused_qkv.weight", "model.vision_model.blocks.0.attn.qkv.weight"),
        ("model.modality_projector.weight", "model.vision_projector.weight"),
        (f"{_DECODER}.0.self_attn.k.weight", "model.language_model.model.layers.0.self_attn.k_proj.weight"),
    ):
        state[released] = state.pop(native)
    model.save(source, state_dict=state, save_original_format=False)
    direct = HyperCLOVAXVisionV2ForConditionalGeneration.load(source, dtype=torch.bfloat16, local_files_only=True)
    torch.testing.assert_close(direct.state_dict(), model.state_dict(), atol=0, rtol=0)

    image = np.arange(8 * 8 * 3).reshape(8, 8, 3).astype(np.uint8)
    video = np.stack((image, image[::-1], image[:, ::-1], image))
    options = {"images": image, "videos": [video, video], "do_sample_frames": False,
                   "video_metadata": [{"fps": 2, "total_num_frames": 4}, {"fps": 4, "total_num_frames": 4}],
                   "return_tensors": "pt"}
    prompt = f"{image_token} Duration 2.0 {video_token} Duration <|video_duration|> {video_token} what changed"
    explicit = prompt.replace("<|video_duration|>", "1.0")
    args = {**options, "text": prompt}
    load_options = {
        "dtypes": DtypeConfig(compute=torch.bfloat16),
        "backend": BACKEND.TORCH, "hub": HubConfig(offline=True), "attn": EagerAttn(),
    }
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=True), fallback=None)
    wrapped = GPTQModel.load(source, quantization=quant, **load_options)
    sample = wrapped.processor(**args)
    torch.testing.assert_close(dict(sample), dict(wrapped.processor(text=explicit, **options)))
    assert sample.image_grid_thw.tolist() == [[1, 4, 4]]
    assert sample.video_grid_thw.tolist() == [[2, 4, 4]] * 2
    assert sample.input_ids.eq(config.video_token_id).sum().item() == 16
    wrapped.quantize(CalibrationConfig(dataset=[dict(sample)], min_length=1), backend=BACKEND.TORCH)
    path = tmp_path / "packed"
    wrapped.save(path)
    packed = GPTQModel.load(path, placement=PlacementConfig(device="cpu"), **load_options)
    assert packed.model.get_input_embeddings().weight is not packed.model.lm_head.weight
    assert {name for name, layer in packed.model.named_modules() if isinstance(layer, BaseQuantLinear)} == {
        f"{_DECODER}.{layer}.{leaf}" for layer in range(2) for leaf in _PROJECTIONS
    }
    expected = model.model.modality_projector.weight.bfloat16()
    torch.testing.assert_close(packed.model.model.modality_projector.weight, expected, atol=0, rtol=0)
    torch.testing.assert_close(dict(packed.processor(**args)), dict(sample))
    with torch.inference_mode():
        torch.testing.assert_close(wrapped(**sample).logits, packed(**sample).logits, atol=0, rtol=0)
        assert packed.generate(**sample, max_new_tokens=2).size(-1) > sample.input_ids.size(-1)


@pytest.mark.parametrize("keep", [0, 2])
def test_hyperclovax_vision_v2_aligned_loss_and_accumulation_count(keep):
    model = HyperCLOVAXVisionV2ForConditionalGeneration(HyperCLOVAXVisionV2Config(**tiny_options())).eval()
    ids = torch.tensor([[1, 4, 5, 2]])
    targets = torch.tensor([[4, 5, 2, -100]])[:, -keep:]
    output = model(ids, labels=ids, shift_labels=targets, logits_to_keep=keep, num_items_in_batch=6)
    expected = torch.nn.functional.cross_entropy(output.logits.transpose(1, 2), targets, reduction="sum") / 6
    torch.testing.assert_close(output.loss, expected)


@pytest.mark.parametrize("modality, token", [("image", 61), ("video", 62)])
@torch.no_grad()
def test_prompt_rows_cannot_split_projected_media(modality, token):
    model = HyperCLOVAXVisionV2ForConditionalGeneration(HyperCLOVAXVisionV2Config(**tiny_options())).eval()
    pixels, other_pixels, other_token = torch.randn(32, 24), torch.randn(24, 24), (62 if modality == "image" else 61)
    grid, other_grid = torch.tensor([[1, 2, 6], [1, 2, 10]]), torch.tensor([[1, 2, 4], [1, 2, 8]])
    img, vid = ((pixels, grid), (other_pixels, other_grid))[::1 if modality == "image" else -1]
    media = {"pixel_values": img[0], "image_grid_thw": img[1], "pixel_values_videos": vid[0], "video_grid_thw": vid[1]}
    captured = []
    handle = model.model.language_model.register_forward_pre_hook(
        lambda _m, _a, kw: captured.append(kw["inputs_embeds"].detach().clone()), with_kwargs=True)
    try:
        ids = torch.ones((2, 15), dtype=torch.long)
        ids[0, :3], ids[1, :5], ids[1, 5:11] = token, token, other_token
        assert model(input_ids=ids, use_cache=False, **media).logits.isfinite().all()
        encode = model.get_image_features if modality == "image" else model.get_video_features
        part_0, part_1 = encode(pixels[:12], grid[:1]).pooler_output[0], encode(pixels[12:], grid[1:]).pooler_output[0]
        torch.testing.assert_close(captured[-1][0, :3], part_0.to(captured[-1]))
        torch.testing.assert_close(captured[-1][1, :5], part_1.to(captured[-1]))
        assert model.generate(input_ids=ids, max_new_tokens=1, num_beams=2, **media).shape[0] == 2
        grouped = torch.ones((2, 15), dtype=torch.long)
        grouped[1, :8], grouped[1, 8:14] = token, other_token
        assert model(input_ids=grouped, use_cache=False, **media).logits.isfinite().all()
        torch.testing.assert_close(captured[-1][1, :8], torch.cat((part_0, part_1), dim=0).to(captured[-1]))
        assert model.generate(input_ids=grouped, max_new_tokens=1, num_beams=2, **media).shape[0] == 2
        swapped, split = grouped.clone(), ids.clone()
        swapped[1, 8], split[0, 3], split[1, 4] = token, token, 1
        captured.clear()
        for bad in (split, swapped):
            with pytest.raises(ValueError, match="placeholder count"):
                model(input_ids=bad, use_cache=False, **media)
            with pytest.raises(ValueError, match="placeholder count"):
                model.generate(input_ids=bad, max_new_tokens=1, num_beams=2, **media)
        assert not captured
    finally:
        handle.remove()
