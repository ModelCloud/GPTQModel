# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Mage-VL parity against the independently evaluated decoder."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


_GROUP = 16
_GATE = "streammind_gate.safetensors"
_ASSETS = (_GATE, "preprocessor_config.json", "video_preprocessor_config.json")


def test_mage_vl_published_weight_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.mage_vl import StandaloneMageVL

    config = {
        "model_type": "mage_vl", "architectures": ["MageVLForConditionalGeneration"], "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen3", "architectures": ["MageVLForConditionalGeneration"], "vocab_size": 151936,
            "hidden_size": 2560, "intermediate_size": 9728, "num_hidden_layers": 36,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "rope_parameters": {"rope_type": "default", "rope_theta": 5000000}, "rms_norm_eps": 1e-6,
        },
        "vision_config": {"text_hidden_size": 2560, "out_hidden_size": 2560},
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True,
                                "version": "gemm"},
    }
    with torch.device("meta"):
        shapes, projections = _source_shapes(StandaloneMageVL(config))
    assert len(shapes) == 696 and len(projections) == 252
    wire = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(wire).hexdigest() == "0689669a4c80c8a424f02342b89994db2a295fa86251154c841cea537b4a7ecb"


def _requests(device):
    def data(grid, *, direct=False):
        grid = torch.tensor(grid, device=device)
        quad = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], device=device)
        coordinates = []
        for i, (frames, _, width) in enumerate(grid.tolist()):
            positions = torch.cat([quad + quad.new_tensor((0, block)) for block in range(0, width, 2)])
            times = torch.arange(frames, device=device).repeat_interleave(len(positions)) * 7 + 11 * i
            coordinates.append(torch.cat((times[:, None], positions.repeat(frames, 1)), dim=1))
        positions = torch.cat(coordinates)
        pixels = torch.linspace(-1., 0.9, positions.size(0) * 12, device=device).reshape(-1, 12)
        if direct:
            return {"pixel_values_videos": pixels, "video_grid_thw": grid, "patch_positions": positions[None]}
        return {"pixel_values": pixels, "image_grid_thw": grid, "patch_positions": positions}

    image_ids = [0, 0, 1, 60, 60, 17, 3]
    image = {**data([[1, 2, 4]]), "attention_mask": torch.tensor([[0, 0, 1, 1, 1, 1, 1]], device=device)}
    return {
        "text": ([1, 6, 9, 17, 3, 20], {}),
        "left_pad_image": (image_ids, image),
        "different_image": (image_ids, {**image, "pixel_values": -image["pixel_values"]}),
        "native_video": ([1, 14, 60, 21, 60, 7], data([[1, 2, 2], [1, 2, 2]])),
        "direct_video": ([1, 14, 61, 61, 61, 61, 61, 7], data([[5, 2, 2]], direct=True)),
    }


def _trace(model, device):
    logits, tokens = {}, {}
    for name, (ids, options) in _requests(device).items():
        ids = torch.tensor([ids], device=device)
        mask = options.get("attention_mask")
        result = model(ids, use_cache=True, **options)
        cache = result.cache
        logits[name + ".prefill"] = (result.logits if mask is None else result.logits[:, mask[0].bool()]).cpu()
        tokens[name] = []
        for index in range(3):
            next_id = result.logits[:, -1:].argmax(-1)
            tokens[name].append(next_id.item())
            if mask is not None:
                mask = torch.cat((mask, torch.ones_like(next_id)), dim=1)
            result = model(next_id, cache=cache, use_cache=True, attention_mask=mask)
            logits[f"{name}.{index}"] = result.logits.cpu()
    return logits, tokens


@torch.inference_mode()
def _worker(source, packed, mode, device):
    from datashoal import SafeTensors

    from tests.test_standalone_llama import _block_model_dependencies

    _block_model_dependencies()
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    options = {}
    if mode == "calibrated":
        options = {"calibration_data": [
            {"input_ids": [ids], **opts} for ids, opts in _requests("cpu").values() if "attention_mask" not in opts
        ], "desc_act": True}
    quantize_checkpoint(source, packed, group_size=_GROUP,
                        checkpoint_format="gemm" if mode == "gemm" else "gptq_v2", **options)
    for name in _ASSETS:
        assert (packed / name).read_bytes() == (source / name).read_bytes()
    weights = dict(checkpoint_tensors(packed))
    projections = [name for name in weights if name.endswith(".qweight")]
    assert len(projections) == 14 and all(name.startswith("model.language_model.layers.") for name in projections)
    if mode == "calibrated":
        groups = weights["model.language_model.layers.0.self_attn.q.g_idx"]
        assert not torch.equal(groups, torch.arange(len(groups), dtype=groups.dtype) // _GROUP)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    traces, expected = _trace(model, device)
    assert not torch.equal(traces["left_pad_image.prefill"], traces["different_image.prefill"])
    requests = _requests(device)
    dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))

    def drain(names, *, compare_media=False):
        emitted = {name: [] for name in names}
        for step in range(18):
            for name, token, done in dispatcher.step():
                emitted[name].append(token)
                assert done == (len(emitted[name]) == 3)
            if compare_media and step == 0:
                first, second = (dispatcher._active[label] for label in ("left_pad_image", "different_image"))
                assert first.pages[0] is not second.pages[0]
        return emitted

    for name, (ids, values) in requests.items():
        dispatcher.submit(name, ids, max_new_tokens=3, processor_inputs=values or None)
    assert drain(requests, compare_media=True) == expected
    dispatcher.submit("radix", requests["text"][0], max_new_tokens=3)
    dispatcher._admit()
    assert dispatcher._active["radix"].position > 0
    assert drain(("radix",))["radix"] == expected["text"]

    for form, field in (("left_pad_image", "image_grid_thw"), ("direct_video", "video_grid_thw")):
        ids, media = requests[form]
        with pytest.raises(ValueError, match="volume"):
            model(torch.tensor([ids], device=device), **{**media, field: media[field] * 2})
    SafeTensors.save(packed.parent / "standalone.safetensors", traces)


@pytest.mark.parametrize("mode", ["gemm", "gptq_v2", "calibrated"])
@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@torch.inference_mode()
def test_mage_vl_packed_prepared_media_and_dispatch(tmp_path, mode, device):
    from datashoal import SafeTensors

    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_mage_vl_local_port import _model
    from tests.test_standalone_beam import unpack_weights

    model = _model(vision={"frame_windows_size": 2})
    source, packed = tmp_path / "source", tmp_path / "packed"
    source.mkdir()
    config = model.config.to_dict()
    config["auto_map"] = {"AutoModel": "untrusted.Invalid"}
    (source / "config.json").write_text(json.dumps(config))
    SafeTensors.save(source / "model.safetensors", model.state_dict(), metadata={"format": "pt"})
    SafeTensors.save(source / _GATE, {"sidecar": torch.ones(3)}, metadata={"format": "pt"})
    for name in _ASSETS[1:]:
        (source / name).write_text('{"patch_size":2}\n')
    subprocess.run([sys.executable, "-m", __name__, str(source), str(packed), mode, device], check=True, timeout=120)
    weights = dict(checkpoint_tensors(packed))
    # The CLIP vision runtime keeps the released ``fc1``/``fc2`` spellings while
    # the vendored oracle uses the canonical ``up``/``down`` names.
    unpacked = {
        key.replace(".mlp.fc1.", ".mlp.up.").replace(".mlp.fc2.", ".mlp.down."): value
        for key, value in unpack_weights(weights, "gemm" if mode == "gemm" else "gptq_v2", _GROUP, torch.float32).items()
    }
    model.load_state_dict(unpacked, strict=True)
    model.to(device)
    expected, _ = _trace(model, device)
    with SafeTensors.load(tmp_path / "standalone.safetensors") as result:
        for name, value in expected.items():
            actual = result.torch(name)
            torch.testing.assert_close(actual, value, rtol=2e-4, atol=2e-5)
            assert torch.equal(actual.argmax(-1), value.argmax(-1))


if __name__ == "__main__":
    torch.set_num_threads(4)
    _worker(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
