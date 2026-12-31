# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint, runtime_checkpoint_key_map
from tests.test_minicpmv_local_port import MiniCPMV, tiny_config
from tests.test_standalone_beam import unpack_weights


def _sample(version, alternate=False):
    grids = ((2, 2), (3, 3)) if version == 1.0 else ((2, 3), (3, 3))
    tiles = [torch.linspace(-1, 1, 3 * rows * cols * 14**2).reshape(3, rows * 14, cols * 14)
             for rows, cols in grids]
    if alternate:
        tiles = [tile.neg() for tile in tiles]
    strips = [tile.unfold(1, 14, 14).unfold(2, 14, 14).permute(0, 3, 1, 2, 4).reshape(3, 14, -1)
              for tile in tiles]
    temporal = version == 4.5
    bounds = [[1, 5]] if temporal else [[1, 5], [6, 10]]
    ids = torch.arange(bounds[-1][1] + 2)[None] + 1
    inputs = {
        "input_ids": ids,
        "pixel_values": [tiles if version < 2.5 else strips],
        "tgt_sizes": [torch.tensor(grids)],
        "image_bound": [torch.tensor(bounds)],
    }
    if temporal:
        inputs["temporal_ids"] = [[[0, 7]]]
    return inputs, tiles


@pytest.mark.parametrize(("version", "batch_vision_input", "fmt"), [
    (1.0, True, "gemm"),
    (2.0, True, "calibrated"),
    (2.5, True, "gemm"),
    (2.5, False, "gptq_v2"),
    (2.6, True, "gptq_v2"),
    (4.0, True, "calibrated"),
    (4.5, True, "calibrated"),
])
@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_minicpmv_packed_media_and_interleaved_decoding(tmp_path, version, batch_vision_input, fmt, device):
    torch.manual_seed(4976)
    options = {}
    if version == 4.0:
        options["rope_parameters"] = {
            "rope_type": "longrope", "rope_theta": 10000.0, "factor": 1.0,
            "original_max_position_embeddings": 10,
            "short_factor": [1.0] * 16, "long_factor": [1.25] * 16,
        }
    config = tiny_config(version, batch_vision_input=batch_vision_input, vision_batch_size=1,
                         attn_implementation="sdpa", **options)
    is_calibrated = fmt == "calibrated"
    fmt = "gptq_v2" if is_calibrated else fmt
    dense = MiniCPMV(config).eval()
    source = tmp_path / "dense"
    source.mkdir()
    payload = config.to_dict() | {"architectures": ["MiniCPMV"]}
    if version < 2.5:
        # Both original release configs encode their revision in slice_mode.
        payload.pop("version")
    (source / "config.json").write_text(json.dumps(payload))
    (source / "modeling_minicpmv.py").write_text("raise AssertionError('checkpoint code ran')")
    state = {name: tensor.contiguous() for name, tensor in dense.state_dict().items()}
    SafeTensors.save(source / "model.safetensors", state)
    rows, tiles = _sample(version)
    alt, _ = _sample(version, alternate=True)
    if is_calibrated:
        captured = []
        projection = dense.llm.model.layers[0].self_attn.q
        with projection.register_forward_pre_hook(lambda _, args: captured.append(args[0])):
            dense(**rows)
            dense(**alt)
            dense(rows["input_ids"])

        def groups(samples):
            order = torch.cat(samples, dim=1).square().sum((0, 1)).argsort(descending=True, stable=True)
            mapping = torch.empty_like(order, dtype=torch.int32)
            mapping[order] = torch.arange(order.numel(), dtype=torch.int32) // 16
            return mapping

        assert not torch.equal(groups(captured[:2]), groups(captured[2:]))
    packed = quantize_checkpoint(source, tmp_path / "packed", group_size=16, checkpoint_format=fmt,
                                 calibration_data=[rows, alt] if is_calibrated else None, desc_act=is_calibrated)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    key_map = runtime_checkpoint_key_map(model, state)
    runtime_state = {key_map[key]: value for key, value in state.items()}
    inverse_map = {runtime: released for released, runtime in key_map.items()}
    tensors = dict(checkpoint_tensors(packed))
    if is_calibrated:
        q_key = runtime_checkpoint_key_map(model, ["llm.model.layers.0.self_attn.q_proj"])
        q_runtime = next(iter(q_key.values()))
        assert torch.equal(tensors[q_runtime + ".g_idx"], groups(captured[:2]))
    assert {key for key in tensors if key.endswith(".qweight")} == {
        key.removesuffix(".weight") + ".qweight" for key, value in runtime_state.items()
        if key.startswith("llm.model.layers.") and key.endswith(".weight") and value.ndim == 2
    }
    for key, value in state.items():
        if key.startswith(("vpm.", "resampler.")):
            packed_key = key if key in tensors else key_map[key]
            assert torch.equal(tensors[packed_key], value)
    dense.load_state_dict(
        {inverse_map.get(key, key): value for key, value in unpack_weights(tensors, fmt, 16, torch.float32).items()},
        strict=True,
    )
    dense.to(device)
    generated_tiles = model.prepare_tiles(tiles)
    for original, generated in zip(rows["pixel_values"][0], generated_tiles["pixel_values"][0], strict=True):
        assert torch.equal(original, generated)
    if version >= 2.5:
        assert torch.equal(rows["tgt_sizes"][0], generated_tiles["tgt_sizes"][0])

    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    expected = {}
    prefill = {}
    text = {"input_ids": rows["input_ids"][:, :8]}
    for name, inputs in (("media", rows), ("contrast", alt), ("text", text)):
        inputs = dict(inputs, input_ids=inputs["input_ids"].to(device))
        want = dense(**inputs, use_cache=True)
        have = model(**inputs, use_cache=True)
        torch.testing.assert_close(have.logits, want.logits, atol=5e-5, rtol=3e-4)
        prefill[name] = have.logits
        token = want.logits[:, -1:].argmax(-1)
        want_next = dense(token, cache=want.cache, use_cache=True)
        have_next = model(token, cache=have.cache, use_cache=True)
        torch.testing.assert_close(have_next.logits, want_next.logits, atol=5e-5, rtol=3e-4)
        expected[name] = [int(token.item()), int(want_next.logits.argmax(-1).item())]
        engine.submit(name, inputs["input_ids"][0].tolist(), max_new_tokens=2,
                      processor_inputs=inputs if name != "text" else None)

    actual = {name: [] for name in expected}
    for _ in range(rows["input_ids"].numel() + 2):
        for name, token, done in engine.step():
            actual[name].append(token)
            assert done == (len(actual[name]) == 2)
    assert actual == expected
    if version == 4.0:
        assert not engine._prefix
    assert (prefill["media"] - prefill["contrast"]).abs().max() > 1e-5
    with pytest.raises(ValueError, match="Image bounds must select"):
        invalid = dict(rows, input_ids=rows["input_ids"].to(device), image_bound=[torch.tensor([[1, 2]])])
        model(**invalid)


def test_unknown_minicpmv_revision_rejects_packed_loading(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "minicpmv", "version": 3.0,
        "quantization_config": {"bits": 4, "group_size": 16, "quant_method": "awq", "version": "gemm"},
    }))
    SafeTensors.save(tmp_path / "model.safetensors", {"unused": torch.empty(1)})
    with pytest.raises(ValueError, match="requires version 1.0, 2.0, 2.5, 2.6, 4.0, or 4.5"):
        load_checkpoint(tmp_path, dtype=torch.float32, device="cpu")
