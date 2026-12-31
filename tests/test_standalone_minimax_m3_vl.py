# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify MiniMax M3 VL release layout and standalone media generation."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from datashoal import SafeTensors
from safetensors.torch import load_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _block_model_dependencies
from tests.test_standalone_minimax_m3 import _load_text_reference, _unpack
from tests.test_standalone_minimax_m3 import source as text_source  # noqa: F401


_IMAGE_TOKEN, _VIDEO_TOKEN = 18, 19
_PATCH_WIDTH = 3 * 2 * 2 * 2


def _reference(text_config, vision_config, projector_width=32):
    from gptqmodel.models.ports.native.minimax_m3_vl.configuration_minimax_m3_vl import MiniMaxM3VLConfig
    from gptqmodel.models.ports.native.minimax_m3_vl.modeling_minimax_m3_vl import (
        MiniMaxM3SparseForConditionalGeneration,
    )

    config = MiniMaxM3VLConfig(
        text_config=text_config, vision_config=vision_config, image_token_index=_IMAGE_TOKEN,
        video_token_index=_VIDEO_TOKEN, projector_hidden_size=projector_width,
    )
    config._attn_implementation = "eager"
    return MiniMaxM3SparseForConditionalGeneration(config).eval()


def _released_vision_name(key):
    if key.startswith("model.vision_tower."):
        return key.removeprefix("model.").replace(
            "vision_tower.", "vision_tower.vision_model.", 1
        ).replace("embeddings.proj.", "embeddings.patch_embedding.").replace(".layers.", ".encoder.layers.")
    if key.startswith("model.multi_modal_projector.merge_"):
        return key.replace("model.multi_modal_projector.merge_", "patch_merge_mlp.")
    if key.startswith("model.multi_modal_projector."):
        return key.removeprefix("model.")
    raise ValueError(key)


@pytest.fixture(scope="module")
def source(text_source, tmp_path_factory):  # noqa: F811
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    text_path, text = text_source
    vision = {
        "hidden_size": 28, "num_attention_heads": 2, "num_hidden_layers": 2,
        "intermediate_size": 56, "patch_size": 2, "temporal_patch_size": 2,
        "spatial_merge_size": 2, "rope_parameters": {"rope_type": "axial", "rope_theta": 121.0},
    }
    torch.manual_seed(332)
    reference = _reference(text, vision)
    config = {
        "model_type": "minimax_m3_vl", "architectures": ["MiniMaxM3SparseForConditionalGeneration"],
        "text_config": text, "vision_config": vision, "image_token_index": _IMAGE_TOKEN,
        "video_token_index": _VIDEO_TOKEN, "projector_hidden_size": 32, "auto_map": {"AutoModel": "bad.Model"},
    }
    path = tmp_path_factory.mktemp("minimax-m3-vl-release")
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    state = {k: v for k, v in checkpoint_tensors(text_path) if k.startswith("language_model.")}
    state.update({
        _released_vision_name(k): v.detach().contiguous()
        for k, v in reference.state_dict().items() if k.startswith(("model.vision_tower.", "model.multi_modal_projector."))
    })
    SafeTensors.save(path / "model.safetensors", state)
    return path, config


def _worker(*args):
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_minimax_m3_vl", *map(str, args)],
        cwd=Path(__file__).resolve().parents[1], check=True, timeout=180,
    )


def _inputs():
    rng = torch.Generator().manual_seed(382)
    ids = torch.tensor([[3, 18, 18, 11, 19, 19, 19, 19, 7, 19, 19, 9, 6]])
    return ids, {
        "pixel_values": torch.randn(8, _PATCH_WIDTH, generator=rng),
        "image_grid_thw": torch.tensor([[1, 2, 4]]),
        "pixel_values_videos": torch.randn(24, _PATCH_WIDTH, generator=rng),
        "video_grid_thw": torch.tensor([[2, 4, 2], [1, 4, 2]]),
    }


@pytest.fixture(scope="module", params=["gemm", "gptq_v2", "calibrated"])
def packed(source, request):
    root, _ = source
    checkpoint_format = request.param
    destination = root / checkpoint_format
    _worker("convert", root, destination, checkpoint_format)
    return destination


def _reference_weights(source, packed, config, device):
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    reference = _reference(config["text_config"], config["vision_config"]).to(device)
    weights = dict(checkpoint_tensors(source))
    vision = {k: weights[_released_vision_name(k)] for k in reference.state_dict()
              if k.startswith(("model.vision_tower.", "model.multi_modal_projector."))}
    assert set(reference.load_state_dict(vision, strict=False).missing_keys) == set(reference.state_dict()) - set(vision)
    text_prefix = "model.language_model."
    packed_weights = _unpack(packed, device)
    text_weights = {
        k.removeprefix(text_prefix): v for k, v in packed_weights.items() if k.startswith(text_prefix)
    }
    _load_text_reference(reference.model.language_model, text_weights, config["text_config"])
    reference.lm_head.weight.copy_(packed_weights["lm_head.weight"])
    return reference


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_minimax_m3_vl_quantization_entry_point(source, packed, tmp_path, device):
    root, config = source
    destination = tmp_path / "observed.safetensors"
    _worker("load", packed, destination, device)
    observed = load_file(destination)
    if packed.name == "calibrated":
        from gptqmodel_torch.checkpoint import checkpoint_tensors

        raw = dict(checkpoint_tensors(packed))
        key = "model.language_model.layers.1.self_attn.indexer.q.g_idx"
        assert not torch.equal(raw[key], torch.arange(64, dtype=torch.int32) // 32)
    model = _reference_weights(root, packed, config, device)
    ids, values = _inputs()
    ids, media = ids.to(device), {k: v.to(device) for k, v in values.items()}
    expected = model(ids, **media, use_cache=False).logits.cpu()
    torch.testing.assert_close(observed["prefill"], expected, atol=3e-5, rtol=3e-4)
    torch.testing.assert_close(observed["cached"], expected[:, -2:], atol=3e-5, rtol=3e-4)
    image = torch.cat(model.get_image_features(media["pixel_values"], media["image_grid_thw"]).pooler_output)
    video = torch.cat(model.get_video_features(media["pixel_values_videos"], media["video_grid_thw"]).pooler_output)
    torch.testing.assert_close(observed["image"], image.cpu(), atol=3e-6, rtol=3e-4)
    torch.testing.assert_close(observed["video"], video.cpu(), atol=3e-6, rtol=3e-4)
    for req, request in enumerate(_requests(media)):
        tokens = ids
        predicted = []
        for _ in range(3):
            token = model(tokens, **request, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            predicted.append(token.item())
            tokens = torch.cat((tokens, token), dim=-1)
        assert observed[f"tokens_{req}"].tolist() == predicted


def _requests(media):
    changed = {**media, "pixel_values": media["pixel_values"].neg(), "pixel_values_videos": media["pixel_values_videos"].flip(0)}
    return media, changed, {}


@torch.inference_mode()
def _run(mode, source, destination, argument):
    _block_model_dependencies()
    if mode == "convert":
        from gptqmodel_torch.checkpoint import quantize_checkpoint

        ids, media = _inputs()
        calibration = [{"input_ids": ids, **request} for request in _requests(media)]
        options = {"calibration_data": calibration, "desc_act": True} if argument == "calibrated" else {}
        quantize_checkpoint(
            source, destination, group_size=32,
            checkpoint_format="gptq_v2" if argument == "calibrated" else argument, **options,
        )
        return
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(source, device=argument, dtype=torch.float32)
    ids, media = _inputs()
    ids, media = ids.to(argument), {k: v.to(argument) for k, v in media.items()}
    kinds = (ids == _IMAGE_TOKEN).long() + 2 * (ids == _VIDEO_TOKEN).long()
    full = model(ids, **media, mm_token_type_ids=kinds).logits
    prefill = model(ids[:, :-2], **media, use_cache=True).cache
    cached = model(ids[:, -2:], cache=prefill, use_cache=True).logits
    assert prefill.get_seq_length() == ids.size(1)
    result = {
        "prefill": full.cpu(), "cached": cached.cpu(),
        "image": model.get_image_features(media["pixel_values"], media["image_grid_thw"]).cpu(),
        "video": model.get_video_features(media["pixel_values_videos"], media["video_grid_thw"]).cpu(),
    }
    changed = model(ids, **_requests(media)[1]).logits
    assert not torch.allclose(changed, full, atol=3e-5, rtol=3e-4)
    assert not torch.allclose(model(ids).logits, full, atol=3e-5, rtol=3e-4)

    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    outputs = [[], [], []]
    for req, request in enumerate(_requests(media)):
        engine.submit(req, ids[0].tolist(), max_new_tokens=3, processor_inputs=request or None)
        if req == 0:
            for key, token, _ in engine.step():
                outputs[key].append(token)
    for _ in range(ids.size(1) + 6):
        for key, token, _ in engine.step():
            outputs[key].append(token)
    result.update({f"tokens_{req}": torch.tensor(tokens) for req, tokens in enumerate(outputs)})
    SafeTensors.save(destination, result)


def test_minimax_m3_vl_media_validation(source, packed):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors

    root, _ = source
    model = load_checkpoint(packed, device="cpu", dtype=torch.bfloat16)
    raw = dict(checkpoint_tensors(root))
    patch = raw["vision_tower.vision_model.embeddings.patch_embedding.weight"]
    torch.testing.assert_close(model.model.vision_tower.patch_embed.weight, patch, atol=0, rtol=0)
    assert model.model.vision_tower.pre_layrnorm.weight.dtype == torch.bfloat16
    ids, media = _inputs()
    assert model(ids, **media).logits.dtype == torch.bfloat16
    with pytest.raises(ValueError, match="both patch values and the corresponding grid"):
        model(ids, pixel_values=media["pixel_values"])
    with pytest.raises(ValueError, match="volume must match"):
        model(ids, **{**media, "image_grid_thw": torch.tensor([[1, 2, 2]])})
    with pytest.raises(ValueError, match="image grids must match each prompt"):
        model(torch.tensor([[3, 18], [3, 18]]), pixel_values=media["pixel_values"], image_grid_thw=media["image_grid_thw"])
    with pytest.raises(ValueError, match="mm_token_type_ids"):
        model(ids, **media, mm_token_type_ids=torch.zeros_like(ids))


def test_minimax_m3_vl_released_vision_manifest(source):
    from gptqmodel_torch.minimax_m3_vl import StandaloneMiniMaxM3VL

    _, tiny = source
    config = {
        **tiny, "vision_config": {}, "projector_hidden_size": 6144,
        "text_config": {**tiny["text_config"], "hidden_size": 6144},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32},
    }
    with torch.device("meta"):
        integrated = _reference(config["text_config"], {}, 6144)
        standalone = StandaloneMiniMaxM3VL(config)
    released = {_released_vision_name(k): tuple(v.shape) for k, v in integrated.state_dict().items()
                if k.startswith(("model.vision_tower.", "model.multi_modal_projector."))}
    encoded = json.dumps(released, sort_keys=True, separators=(",", ":")).encode()
    assert len(released) == 523
    assert hashlib.sha256(encoded).hexdigest() == "934d1506c2f95c6c291159ccc53bdb351b2bf6f5509669ba4b72ba81e37bb9ec"
    from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map

    key_map = runtime_checkpoint_key_map(standalone, released)
    shapes = {key_map[key]: tuple(value) for key, value in released.items()}
    assert shapes == {k: tuple(v.shape) for k, v in standalone.state_dict().items()
                      if k.startswith(("model.vision_tower.", "model.multi_modal_projector.", "model.patch_merge_mlp."))}


if __name__ == "__main__":
    torch.set_num_threads(2)
    _run(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
