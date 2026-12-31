# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepared Hy4 image and video packing, cache continuation, and dispatch."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    from safetensors.torch import load_file, save_file
    from transformers import HYV4VLConfig, HYV4VLForConditionalGeneration

    from tests.test_hy_v4_vl_local_port import tiny_config

    with torch.random.fork_rng(), torch.inference_mode():
        torch.manual_seed(712)
        config = tiny_config()
        # Several scoring heads make ReLU-zero ties rare while keeping the index sparse.
        config["text_config"].update(kv_lora_rank=16, index_n_heads=12)
        config["vision_config"]["max_image_size"] = 32
        model = HYV4VLForConditionalGeneration(HYV4VLConfig(**config)).eval()
        source = tmp_path_factory.mktemp("hy4-vision")
        model.save_pretrained(source, save_original_format=True)
    checkpoint = source / "model.safetensors"
    state = {
        name.replace(".hc_pre.hc_attn_layer.", ".hc_attn_layer.hc_pre.")
        .replace(".hc_pre.hc_mlp_layer.", ".hc_mlp_layer.hc_pre.")
        .replace(".hc_head.hc_pre.", ".hc_head."): data
        for name, data in load_file(checkpoint).items()
    }
    assert "vit.embeddings.position_embedding.weight" in state
    state["model.dfly_layers.confidence_head.proj.bias"] = torch.ones(1)
    save_file(state, checkpoint)
    return source


def test_hyv4vl_release_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.hy_v4_vl import StandaloneHYV4VL

    config = {
        "model_type": "hy_v4_vl",
        "text_config": {
            "model_type": "hy_v4", "hidden_size": 6144, "intermediate_size": 18432, "num_hidden_layers": 78,
            "num_attention_heads": 64, "num_key_value_heads": 8, "vocab_size": 120832, "qk_head_dim": 256,
        },
        "vision_config": {},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True},
    }
    with torch.device("meta"):
        model = StandaloneHYV4VL(config)
        shapes, packed = _source_shapes(model)
    assert len(shapes) == 61610
    assert len(packed) == 59880
    assert sum(name.startswith("model.vision_tower.") for name in shapes) == 649
    # The text and vision towers register their post-attention norms as post_attn_layernorm.
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "d516c5cca47e921e4be8fe17450bffef749b97428a3b7ac4c7b581f6c403f3e6"


def _prompts(device):
    rng = torch.Generator().manual_seed(298)
    image = torch.randn(24, 48, generator=rng).to(device)
    video = torch.randn(16, 48, generator=rng).to(device)
    grid_image = torch.tensor([[1, 4, 6]], device=device)
    grid_video = torch.tensor([[2, 2, 4]], device=device)
    options = {"pixel_values": image, "image_grid_thw": grid_image}
    video_options = {"pixel_values_videos": video, "video_grid_thw": grid_video}
    image_ids = [46] * 8
    video_ids = [47, 47, 47, 3, 47, 47, 47]
    requests = (
        ("text", [1, 4, 8, 2], {}),
        ("image", [1, *image_ids, 4, 8], options),
        ("contrast", [1, *image_ids, 4, 8], {**options, "pixel_values": -image}),
        ("video", [1, *video_ids, 4, 8], video_options),
        ("mixed", [1, *image_ids, 4, *video_ids, 8], {**options, **video_options}),
    )
    for name, ids, payload in requests:
        ids = torch.tensor([ids], device=device)
        if payload:
            payload = {**payload, "mm_token_type_ids": (ids == 46).long() + 2 * (ids == 47).long()}
        yield name, ids, payload


@torch.inference_mode()
def _trace(model, device):
    observations = {}
    tokens = {}
    for name, ids, options in _prompts(device):
        step = model(ids, **options, use_cache=True)
        observations[f"{name}.prefill"] = step.logits.cpu()
        generated = []
        for index in range(3):
            token = step.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(token.item())
            step = model(token, cache=step.cache, use_cache=True)
            observations[f"{name}.cached{index}"] = step.logits.cpu()
        tokens[name] = generated
    observations["tokens"] = torch.tensor(list(tokens.values()))
    return observations, tokens


def _verify_dispatch(model, device, tokens):
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=5))
    history = {key: [] for key in tokens}
    for name, ids, options in _prompts(device):
        engine.submit(name, ids[0].tolist(), processor_inputs=options or None, max_new_tokens=3)
    for name, token, done in engine.step():
        history[name].append(token)
        assert not done
    images = [engine._active[name].pages[0] for name in ("image", "contrast")]
    assert images[0] is not images[1]
    for _ in range(20):
        for name, token, done in engine.step():
            history[name].append(token)
            assert done == (len(history[name]) == 3)
        if all(len(row) == 3 for row in history.values()):
            break
    assert history == tokens


@torch.inference_mode()
def _standalone(source, packed, checkpoint_format, device):
    from safetensors.torch import save_file

    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=checkpoint_format)
    model = load_checkpoint(packed, device=device)
    assert model.model.language_model.layers[1].self_attn.indexer is None
    assert model.lm_head.weight.dtype == torch.float32
    tensors = dict(checkpoint_tensors(packed))
    assert torch.equal(tensors["model.dfly_layers.confidence_head.proj.bias"], torch.ones(1))
    assert all(key.startswith("model.language_model.layers.") for key in tensors if key.endswith(".qweight"))
    traces, tokens = _trace(model, device)
    _verify_dispatch(model, device, tokens)

    cases = {name: (ids, options) for name, ids, options in _prompts(device)}
    ids, image = cases["image"]
    traces["image.features"] = model.get_image_features(image["pixel_values"], image["image_grid_thw"]).cpu()
    _, video = cases["video"]
    traces["video.features"] = model.get_video_features(video["pixel_values_videos"], video["video_grid_thw"]).cpu()
    with pytest.raises(ValueError, match="media spans"):
        model(ids[:, :-3], **{k: v for k, v in image.items() if k != "mm_token_type_ids"})
    with pytest.raises(ValueError, match="whole spatial merge"):
        model(ids, **{**image, "image_grid_thw": torch.tensor([[1, 3, 8]], device=device)})
    save_file(traces, packed.parent / "trace.safetensors")


@pytest.mark.parametrize("checkpoint_format", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@torch.inference_mode()
def test_hyv4vl_packed_media_and_dispatch(source, tmp_path, checkpoint_format, device):
    from safetensors.torch import load_file

    from gptqmodel.models.ports.hy_v4_vl import HYV4VLConfig, HYV4VLForConditionalGeneration
    from tests.test_standalone_qwen2_vl import _glm_fuse_reference_experts, _glm_unpacked_state

    packed = tmp_path / "packed"
    subprocess.run(
        [sys.executable, "-m", __name__, str(source), str(packed), checkpoint_format, device],
        check=True, timeout=180,
    )
    config = HYV4VLConfig.load(source, attn_implementation="eager")
    model = HYV4VLForConditionalGeneration(config).eval().to(device)
    model.set_experts_implementation("eager")
    state = _glm_unpacked_state(packed, device)
    # Standalone CLIP/Hunyuan vision keeps the released ``fc1``/``fc2`` names,
    # while the package port uses the canonical ``up``/``down`` leaves.
    state = {
        key.replace(".mlp.fc1.", ".mlp.up.").replace(".mlp.fc2.", ".mlp.down."): value
        for key, value in state.items()
    }
    state.pop("model.dfly_layers.confidence_head.proj.bias")
    _glm_fuse_reference_experts(state, config.text_config.n_routed_experts)
    model.load_state_dict(state, strict=True)
    expected, _ = _trace(model, device)
    for name, _, options in _prompts(device):
        if name == "image":
            values = model.model.get_image_features(options["pixel_values"], options["image_grid_thw"]).pooler_output
            expected["image.features"] = torch.cat(values).cpu()
        if name == "video":
            values = model.model.get_video_features(options["pixel_values_videos"], options["video_grid_thw"]).pooler_output
            expected["video.features"] = torch.cat(values).cpu()
    actual = load_file(tmp_path / "trace.safetensors")
    torch.testing.assert_close(actual.pop("tokens"), expected.pop("tokens"), rtol=0, atol=0)
    # Blackwell (SM 12.0) reassociates the fused prefill reductions, which moves
    # logits by up to ~4.3e-5 while the argmax tokens stay identical.  Keep the
    # CPU gate strict and only widen the absolute bound on CUDA.
    atol = 6e-5 if device == "cuda" else 3e-5
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=atol)


if __name__ == "__main__":
    _standalone(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4])
