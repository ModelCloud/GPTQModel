# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_standalone_beam import unpack_weights


def _source(directory, dtype, *, parallel=16):
    from gptqmodel.models.ports.agnes.modeling_agnes import AgnesForConditionalGeneration
    from tests.test_agnes_local_port import tiny_config

    config = tiny_config(parallel=parallel)
    config.text_config.linear_key_head_dim = 8
    config.text_config.linear_value_head_dim = 8
    config.architectures = ["AgnesForConditionalGeneration"]
    config.auto_map = {"AutoModelForImageTextToText": "must_not_import.Model"}
    model = AgnesForConditionalGeneration.build(config, attn_implementation="eager").eval()
    rope = model.model.visual.rotary_pos_emb
    frequency = rope.inv_freq.clone()
    rng = torch.Generator().manual_seed(316)
    for name, weight in sorted(model.named_parameters()):
        center = 0.9 if name.endswith(("delta_attn.norm.weight", "norm1.weight", "norm2.weight")) else 0.0
        weight.copy_(torch.rand(weight.shape, generator=rng) * 0.35 - 0.175 + center)
    model.to(dtype=dtype)
    rope.inv_freq = frequency
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config.to_dict()), encoding="utf-8")
    state = dict(model.state_dict())
    state["mtp.fc.weight"] = torch.arange(64, dtype=dtype).reshape(8, 8)
    sidecar = {key: state.pop(key) for key in tuple(state) if ".parallel_ffn." in key}
    shards = {"model-00001.safetensors": state}
    if sidecar:
        shards["model-parallel-ffn.safetensors"] = sidecar
    index = {}
    for name, values in shards.items():
        SafeTensors.save(directory / name, values, metadata={"format": "pt"})
        index.update(dict.fromkeys(values, name))
    total_bytes = sum(weight.nbytes for weights in shards.values() for weight in weights.values())
    payload = {"metadata": {"total_size": total_bytes}, "weight_map": index}
    (directory / "model.safetensors.index.json").write_text(json.dumps(payload), encoding="utf-8")
    return model


def _media(device):
    picture = torch.tensor([[4, 62, 60, 60, 60, 60, 60, 60, 63, 11, 6]], device=device)
    picture_inputs = {
        "mm_token_type_ids": picture.eq(60).long(),
        "pixel_values": torch.linspace(-1, 1, 24 * 12, device=device).reshape(24, 12),
        "image_grid_thw": torch.tensor([[1, 4, 6]], device=device),
    }
    video = torch.tensor([[7, 62, 61, 61, 61, 61, 63, 5, 62, 61, 61, 61, 61, 63, 3]], device=device)
    video_inputs = {
        "mm_token_type_ids": video.eq(61).long() * 2,
        "pixel_values_videos": torch.linspace(1, -1, 32 * 12, device=device).reshape(32, 12),
        "video_grid_thw": torch.tensor([[2, 4, 4]], device=device),
    }
    return picture, picture_inputs, video, video_inputs


def _oracle_weights(oracle, packed, fmt, dtype):
    weights = dict(checkpoint_tensors(packed))
    mtp_weight = weights.pop("mtp.fc.weight")
    assert mtp_weight.dtype == dtype
    state = oracle.state_dict()
    for key, value in weights.items():
        if key in state:
            torch.testing.assert_close(value, state[key], atol=0, rtol=0)
    oracle.load_state_dict(state | unpack_weights(weights, fmt, 16, dtype), strict=True)
    return oracle


def _decode(oracle, prompt, values, count):
    out = oracle(prompt, **values, use_cache=True)
    tokens = []
    for _ in range(count):
        next_id = out.logits[:, -1:].argmax(-1)
        tokens.append(next_id.item())
        out = oracle(next_id, cache=out.cache, use_cache=True)
    return tokens


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable",
))])
@pytest.mark.parametrize("fmt", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_agnes_packed_delta_media_and_paged_dispatch(tmp_path, device, fmt, dtype):
    source, packed = tmp_path / "source", tmp_path / "packed"
    oracle = _source(source, dtype)
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=fmt)
    oracle = _oracle_weights(oracle, packed, fmt, dtype).to(device)
    model = load_checkpoint(packed, device=device, dtype=dtype)
    picture, picture_inputs, video, video_inputs = _media(device)
    text = torch.tensor([[3, 5, 7, 9, 11, 7, 6]], device=device)
    requests = {"picture": (picture, picture_inputs), "video": (video, video_inputs), "text": (text, {})}
    tolerance = {"atol": 2e-5, "rtol": 3e-5} if dtype == torch.float32 else {"atol": 0.022, "rtol": 0.025}
    for ids, values in requests.values():
        native, expected = (run(ids, **values, use_cache=True) for run in (model, oracle))
        torch.testing.assert_close(native.logits, expected.logits, **tolerance)
        assert set(native.cache.kv) == {1}
        assert set(native.cache.layers) == set(native.cache.convolution) == {(0, 0)}
        if dtype == torch.bfloat16 and device == "cpu" and not values:
            # Inspect the FP32 recurrence itself. Final BF16 logits can hide
            # the difference if Q/K were normalized after widening to FP32.
            torch.testing.assert_close(
                native.cache.get_recurrent_state(0), expected.cache.layers[0].recurrent_states[0],
                atol=2e-6, rtol=2e-5,
            )
        for chunk in (text[:, :2], text[:, 2:3]):
            native = model(chunk, cache=native.cache, use_cache=True)
            expected = oracle(chunk, cache=expected.cache, use_cache=True)
            torch.testing.assert_close(native.logits, expected.logits, **tolerance)
    scheduler = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=3))
    for key, (ids, values) in requests.items():
        scheduler.submit(key, ids[0].tolist(), processor_inputs=values or None, max_new_tokens=3)
    generated = {key: [] for key in requests}
    for _ in range(32):
        for key, token, done in scheduler.step():
            generated[key].append(token)
            assert done == (len(generated[key]) == 3)
        if all(len(tokens) == 3 for tokens in generated.values()):
            break
    assert generated == {key: _decode(oracle, ids, values, 3) for key, (ids, values) in requests.items()}
    scheduler.submit("repeat", text[0].tolist(), max_new_tokens=1)
    scheduler._admit()
    assert scheduler._active["repeat"].position >= 4


@pytest.mark.parametrize("parallel", [0, 16])
@torch.inference_mode()
def test_agnes_cached_visual_append_and_prepared_calibration(tmp_path, parallel):
    source, packed = tmp_path / "source", tmp_path / "packed"
    oracle = _source(source, torch.float32, parallel=parallel)
    picture, picture_inputs, video, video_inputs = _media("cpu")
    rows = [picture_inputs | {"input_ids": picture}, video_inputs | {"input_ids": video}]
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format="gptq_v2", calibration_data=rows, desc_act=True)
    weights = dict(checkpoint_tensors(packed))
    assert len([key for key in weights if key.endswith("g_idx")]) == (19 if parallel else 13)
    oracle = _oracle_weights(oracle, packed, "gptq_v2", torch.float32)
    model = load_checkpoint(packed, device="cpu", dtype=torch.float32)
    picture = torch.cat((picture.new_zeros((1, 2)), picture), -1)
    picture_inputs["mm_token_type_ids"] = picture.eq(60).long()
    pad = picture.ne(0).long()
    native = model(picture, attention_mask=pad, **picture_inputs, use_cache=True)
    expected = oracle(picture, attention_mask=pad, **picture_inputs, use_cache=True)
    for ids, inputs in ((video, video_inputs), (video[:, :1], {})):
        native = model(ids, **inputs, cache=native.cache, use_cache=True)
        expected = oracle(ids, **inputs, cache=expected.cache, use_cache=True)
        torch.testing.assert_close(native.logits, expected.logits, atol=2e-5, rtol=3e-5)
