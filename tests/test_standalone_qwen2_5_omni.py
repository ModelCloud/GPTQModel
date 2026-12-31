# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check a packed Qwen2.5-Omni Thinker against the released reference equations."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


_GROUP = 16
_AUDIO, _AUDIO_START, _AUDIO_END = 88, 89, 90
_IMAGE, _VIDEO, _VISION_START, _VISION_END = 91, 92, 93, 94
_DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))]


def _meta_config(width=32, hidden=64, heads=4, groups=2, depth=2, vocab=96):
    tower_width = 32 if width == 32 else 1280
    full_size = width != 32
    thinker = {
        "audio_token_id": _AUDIO, "audio_start_token_id": _AUDIO_START, "audio_end_token_id": _AUDIO_END,
        "image_token_id": _IMAGE, "video_token_id": _VIDEO, "vision_start_token_id": _VISION_START,
        "vision_end_token_id": _VISION_END, "position_id_per_seconds": 25, "seconds_per_chunk": 2,
        "text_config": {
            "model_type": "qwen2_5_omni_text", "hidden_size": width, "intermediate_size": hidden, "vocab_size": vocab,
            "num_hidden_layers": depth, "num_attention_heads": heads, "num_key_value_heads": groups,
            "tie_word_embeddings": False, "use_sliding_window": False, "rope_theta": 1_000_000,
            "rope_scaling": {"rope_type": "default", "mrope_section": [16, 24, 24] if full_size else [1, 1, 2]},
        },
        "audio_config": {
            "d_model": tower_width, "encoder_attention_heads": 20 if full_size else 4,
            "encoder_ffn_dim": 5120 if full_size else 64, "encoder_layers": 32 if full_size else 1,
            "num_mel_bins": 128 if full_size else 8, "output_dim": width, "n_window": 100 if full_size else 6,
        },
        "vision_config": {
            "hidden_size": tower_width, "out_hidden_size": width, "embed_dim": tower_width,
            "intermediate_size": 3420 if full_size else 64, "num_heads": 16 if full_size else 4,
            "depth": 32 if full_size else 2, "fullatt_block_indexes": [7, 15, 23, 31] if full_size else [1],
            "patch_size": 14 if full_size else 2, "spatial_merge_size": 2, "temporal_patch_size": 2,
            "in_channels": 3, "window_size": 112 if full_size else 8, "hidden_act": "silu",
        },
    }
    return {"model_type": "qwen2_5_omni", "architectures": ["Qwen2_5OmniModel"], "thinker_config": thinker}


def _release_name(name):
    for modern, release in (
        ("model.language_model.", "thinker.model."),
        ("model.visual.", "thinker.visual."),
        ("model.audio_tower.", "thinker.audio_tower."),
        ("lm_head.", "thinker.lm_head."),
    ):
        if name.startswith(modern):
            return release + name[len(modern):]
    raise AssertionError(name)


def _inputs(device):
    rng = torch.Generator().manual_seed(988)
    video_grid = torch.tensor([[2, 2, 4]], device=device)
    image_grid = torch.tensor([[1, 2, 6]], device=device)
    ids = [8, _VISION_START, *([_IMAGE] * 3), _VISION_END, 11, _VISION_START, _AUDIO_START,
           *([_VIDEO] * 4), *([_AUDIO] * 7), _AUDIO_END, _VISION_END, 19]
    features = torch.randn(1, 8, 28, generator=rng)
    return {
        "input_ids": torch.tensor([ids], device=device),
        "attention_mask": torch.ones(1, len(ids), dtype=torch.long, device=device),
        "pixel_values": torch.randn(12, 24, generator=rng).to(device),
        "image_grid_thw": image_grid,
        "pixel_values_videos": torch.randn(16, 24, generator=rng).to(device),
        "video_grid_thw": video_grid,
        "video_second_per_grid": torch.tensor([0.16], device=device),
        "input_features": features.to(device),
        "feature_attention_mask": (torch.arange(28)[None] < 27).long().to(device),
    }


def _hf_thinker(raw, *, device="cpu"):
    from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import Qwen2_5OmniThinkerConfig
    from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniThinkerForConditionalGeneration

    config = Qwen2_5OmniThinkerConfig(**raw)
    torch.manual_seed(29)
    model = Qwen2_5OmniThinkerForConditionalGeneration(config)
    model.set_attn_implementation("sdpa")
    return model.eval().to(device)


@torch.inference_mode()
def _dequantize(state, name, awq, group):
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28] if awq else list(range(0, 32, 4)))
    words, zeros, scales = (state[name + "." + part] for part in ("qweight", "qzeros", "scales"))
    zeros = ((zeros.long().unsqueeze(-1) >> shifts) & 15).flatten(1)
    if awq:
        ninputs = words.size(0)
        indices = torch.arange(ninputs) // group
    else:
        indices = state[name + ".g_idx"].long()
        ninputs = indices.numel()
    out = torch.empty(scales.size(1), ninputs)
    for start in range(0, ninputs, 128):
        end = min(start + 128, ninputs)
        if awq:
            codes = ((words[start:end].long().unsqueeze(-1) >> shifts) & 15).flatten(1)
        else:
            tile = words[start // 8:end // 8].long()
            codes = ((tile[:, None, :] >> shifts[None, :, None]) & 15).flatten(0, 1)
        rows = indices[start:end]
        out[:, start:end] = ((codes - zeros[rows]) * scales[rows].float()).T
    return out


@pytest.fixture(scope="module")
def omni_source(tmp_path_factory):
    from datashoal import SafeTensors

    source = tmp_path_factory.mktemp("qwen25-omni") / "source"
    source.mkdir()
    config = _meta_config()
    model = _hf_thinker(config["thinker_config"])
    with torch.no_grad():
        bias = model.model.audio_tower.conv1.bias
        bias.copy_(torch.linspace(-0.5, 0.75, bias.numel(), dtype=bias.dtype))
    weights = {_release_name(name): tensor.contiguous() for name, tensor in model.state_dict().items()}
    weights["talker.model.norm.weight"] = torch.arange(12, dtype=torch.float32)
    weights["token2wav.speech_stub"] = torch.arange(5, dtype=torch.bfloat16)
    SafeTensors.save(source / "model.safetensors", weights, metadata={"format": "pt"})
    (source / "config.json").write_text(json.dumps(config))
    return source


@pytest.fixture(scope="module", params=["gemm", "gptq_v2"])
def omni_packed(omni_source, request):
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    result = omni_source.parent / request.param
    return quantize_checkpoint(omni_source, result, group_size=_GROUP, checkpoint_format=request.param)


@torch.inference_mode()
def _run_packed(path, device, output):
    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from datashoal import SafeTensors

    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(path, device=device, dtype=torch.float32)
    inputs = _inputs(device)
    prompt = inputs["input_ids"][0].tolist()
    media = {name: value for name, value in inputs.items() if name != "input_ids"}
    recording, counts = model._audio_recordings(inputs["input_features"], inputs["feature_attention_mask"], None)
    prepared = {
        "audio": model.model.audio_tower(recording),
        "image": model.model.visual(inputs["pixel_values"], inputs["image_grid_thw"]),
        "video": model.model.visual(inputs["pixel_values_videos"], inputs["video_grid_thw"]),
    }
    positions, delta = model._positions(
        inputs["input_ids"], inputs["attention_mask"], inputs["image_grid_thw"],
        inputs["video_grid_thw"], inputs["video_second_per_grid"], counts,
    )
    prefix = model(**inputs, use_cache=True)
    append = torch.tensor([[6, 21]], device=device)
    # A second prefill must produce its own rotary offset without affecting the first.
    changed = dict(media, input_features=-media["input_features"], video_second_per_grid=torch.tensor([0.4], device=device))
    other = model(input_ids=inputs["input_ids"], **changed, use_cache=True)
    assert not torch.equal(prefix.logits, other.logits)
    direct = model(append, cache=prefix.cache)
    other_direct = model(append, cache=other.cache)
    repeat = model(**inputs, use_cache=True)
    torch.testing.assert_close(model(append, cache=repeat.cache).logits, direct.logits, rtol=0, atol=0)

    def run(requests):
        dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        for key, options in requests.items():
            dispatcher.submit(key, prompt, max_new_tokens=3, processor_inputs=options)
        results = {key: [] for key in requests}
        for _ in range(5):
            for name, token, done in dispatcher.step():
                results[name].append(token)
                assert done == (len(results[name]) == 3)
            active = list(dispatcher._active.values())
            if len(active) == 2:
                assert {id(page) for page in active[0].pages}.isdisjoint(id(page) for page in active[1].pages)
        assert not dispatcher._prefix
        return results

    assert run({"a": media, "b": changed}) == {**run({"a": media}), **run({"b": changed})}
    # Invalid media must fail before a caller's existing cache has been updated.
    before = other.cache.get_seq_length()
    with pytest.raises(ValueError, match="initial prefill"):
        model(**inputs, cache=other.cache)
    assert other.cache.get_seq_length() == before
    SafeTensors.save(output, {
        **{name: tensor.cpu().contiguous() for name, tensor in prepared.items()},
        "positions": positions.cpu().contiguous(), "delta": delta.cpu().contiguous(),
        "prefill": prefix.logits.cpu().contiguous(), "cached": direct.logits.cpu().contiguous(),
        "other_cached": other_direct.logits.cpu().contiguous(),
    }, metadata={"format": "pt"})


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_qwen_omni_preserves_release_layout_and_paged_generation(omni_source, omni_packed, device, tmp_path):
    from datashoal import SafeTensors

    from gptqmodel_torch.checkpoint import checkpoint_tensors

    config = json.loads((omni_source / "config.json").read_text())
    reference = _hf_thinker(config["thinker_config"], device=device)
    packed = dict(checkpoint_tensors(omni_packed))
    original = dict(checkpoint_tensors(omni_source))
    assert all(torch.equal(packed[aux], original[aux]) for aux in original if not aux.startswith("thinker."))
    weights = {}
    for key in reference.state_dict():
        released = _release_name(key)
        if released in packed:
            weights[key] = packed[released]
        else:
            weights[key] = _dequantize(packed, released.removesuffix(".weight"), omni_packed.name == "gemm", _GROUP)
    reference.load_state_dict(weights)

    prompt = _inputs(device)
    audio = reference.get_audio_features(
        prompt["input_features"], prompt["feature_attention_mask"]
    ).pooler_output
    image = torch.cat(reference.get_image_features(prompt["pixel_values"], prompt["image_grid_thw"]).pooler_output)
    video = torch.cat(reference.get_video_features(prompt["pixel_values_videos"], prompt["video_grid_thw"]).pooler_output)
    positions, delta = reference.get_rope_index(
        prompt["input_ids"], prompt["image_grid_thw"], prompt["video_grid_thw"], prompt["attention_mask"],
        True, prompt["feature_attention_mask"].sum(-1), prompt["video_second_per_grid"],
    )
    prefix = reference(**prompt, position_ids=positions, use_cache=True)
    append = torch.tensor([[6, 21]], device=device)
    continuation = (torch.arange(prompt["input_ids"].size(1), prompt["input_ids"].size(1) + 2, device=device)
                    + delta).unsqueeze(0).expand(3, -1, -1)
    cached = reference(append, cache=prefix.cache, position_ids=continuation, use_cache=True).logits
    capture = tmp_path / "candidate.safetensors"
    subprocess.run([sys.executable, "-m", "tests.test_standalone_qwen2_5_omni",
                    str(omni_packed), device, str(capture)], check=True, timeout=180)
    with SafeTensors.load(capture) as output:
        for key, expected in {
            "audio": audio, "image": image, "video": video, "positions": positions, "delta": delta,
            "prefill": prefix.logits, "cached": cached,
        }.items():
            torch.testing.assert_close(output.torch(key), expected.cpu(), atol=2e-5, rtol=3e-5, msg=lambda msg: f"{key}: {msg}")


@torch.inference_mode()
def test_qwen_omni_integrated_audio_masks_partial_convolution_chunk(omni_source):
    from gptqmodel.models.ports.native.qwen2_5_omni.thinker import (
        Qwen2_5OmniAudioEncoder,
        Qwen2_5OmniAudioEncoderConfig,
    )
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    config = json.loads((omni_source / "config.json").read_text())["thinker_config"]
    reference = _hf_thinker(config)
    native = Qwen2_5OmniAudioEncoder(Qwen2_5OmniAudioEncoderConfig(**config["audio_config"])).eval()
    native.set_attn_implementation("sdpa")
    prefix = "thinker.audio_tower."
    weights = {key[len(prefix):]: value for key, value in checkpoint_tensors(omni_source) if key.startswith(prefix)}
    from gptqmodel_torch.attention_keys import canonicalize_attn_key
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

    native.load_state_dict(
        {canonicalize_checkpoint_leaf(canonicalize_attn_key(key)): value for key, value in weights.items()}
    )
    reference.model.audio_tower.load_state_dict(weights)
    prompt = _inputs("cpu")
    features, mask = prompt["input_features"], prompt["feature_attention_mask"]
    actual = native(features.transpose(1, 2)[mask.bool()].T, feature_lens=mask.sum(-1)).pooler_output
    expected = reference.get_audio_features(features, mask).pooler_output
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize(("args", "count", "digest"), [
    ((2048, 11008, 16, 2, 36, 151936), 1442, "d38ebea7aed9374ab5649fbb516d15b1ee9824c8c6d89eb38407f2aa99151601"),
    ((3584, 18944, 28, 4, 28, 152064), 1346, "4986021785b686ad90705907f52889a31fa8a5db5a17d7025ab5afe7b957080d"),
], ids=["3B", "7B"])
def test_qwen_omni_released_thinker_inventory(args, count, digest):
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.qwen2_5_omni import StandaloneQwen25Omni

    config = _meta_config(*args)
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128, "version": "gemm"}
    with torch.device("meta"):
        model = StandaloneQwen25Omni(config)
    shapes, packable = _source_shapes(model)
    assert len(shapes) == count and len(packable) == 7 * args[4]
    inventory = {model.checkpoint_export_key(name): shape for name, shape in shapes.items()}
    assert hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == digest


if __name__ == "__main__":
    _, packed_dir, target_device, capture_path = sys.argv
    torch.set_num_threads(2)
    _run_packed(Path(packed_dir), target_device, Path(capture_path))


@pytest.mark.parametrize(("family", "default_frames"), [("qwen2_5_omni", 200), ("qwen3_omni_moe", 100)])
def test_omni_audio_window_geometry_round_trips(family, default_frames):
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    audio = {"max_source_positions": 80}
    source = {"model_type": family, "thinker_config": {"audio_config": audio}}
    cfg = model_dimensions(source)
    window = cfg["thinker_config"]["audio_config"]["audio_window"]
    assert (window.chunk_frames, window.max_positions) == (default_frames, 80)
    assert checkpoint_dimensions(cfg, source=source) == source
    custom = {"audio_window": {"half_window": 12, "max_positions": 40}}
    grouped = model_dimensions({"model_type": family, "thinker_config": {"audio_config": custom}})
    assert grouped["thinker_config"]["audio_config"]["audio_window"].chunk_frames == 24
    wire = checkpoint_dimensions(grouped)
    assert wire["thinker_config"]["audio_config"] == {"n_window": 12, "max_source_positions": 40}
