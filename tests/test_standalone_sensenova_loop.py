# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SenseNova fixed visits, raw AWQ embedding rows and prepared-media decoding."""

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


def _media():
    # Two video temporal groups and a rectangular image grid make all rotary axes observable.
    ids = torch.tensor([[1, 62, 60, 60, 63, 5, 62, 61, 63, 8, 62, 61, 63, 9, 11, 12]])
    rng = torch.Generator().manual_seed(801)
    args = {
        "pixel_values": torch.randn(8, 24, generator=rng), "image_grid_thw": torch.tensor([[1, 2, 4]]),
        "pixel_values_videos": torch.randn(8, 24, generator=rng), "video_grid_thw": torch.tensor([[2, 2, 2]]),
        "mm_token_type_ids": (ids == 60).long() + 2 * (ids == 61).long(),
    }
    return ids, args


@pytest.fixture(scope="module", params=["default", "yarn"])
def oracle(request):
    from gptqmodel.models.ports.sensenova_loop import SenseNovaLoopConfig, SenseNovaLoopForConditionalGeneration
    from tests.eager_ssm_kernels import eager_torch_ssm_kernels
    from tests.test_sensenova_loop_local_port import raw_config

    raw = raw_config(loop=(1, 3, 2), mhc={"start": 1, "end": 3, "streams": 2, "iterations": 20, "fixed_identity": False})
    text = raw["text_config"]
    text.update(num_hidden_layers=4, layer_types=["linear_attention", "linear_attention", "full_attention", "full_attention"])
    rope = text["rope_parameters"]
    rope.update(rope_type=request.param, partial_rotary_factor=1.0, mrope_section=[2, 1, 1])
    if request.param == "yarn":
        rope.update(factor=2.0, original_max_position_embeddings=1024)
        text.update(max_position_embeddings=2048)
    torch.manual_seed(735)
    config = SenseNovaLoopConfig(**raw)
    config._attn_implementation = "eager"
    model = SenseNovaLoopForConditionalGeneration(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".mhc_" in name:
                parameter.add_(torch.randn_like(parameter) * 0.3)
            elif name.endswith("A_log") or name.endswith("dt_bias"):
                continue
            else:
                parameter.add_(torch.randn_like(parameter) * 0.05)
    with eager_torch_ssm_kernels():
        yield model


def _write(root, oracle):
    root.mkdir()
    settings = {**oracle.config.to_dict(), "auto_map": {"AutoModel": "remote.Invalid"}}
    (root / "config.json").write_text(json.dumps(settings))
    tensors = {name: value.clone() for name, value in oracle.state_dict().items()}
    # Precision canary and two passthrough owners with distinct payload dtypes.
    tensors["model.language_model.layers.1.mhc_attn.bias"][0] = 1 + 2**-12
    tensors["model.language_model.loop_gate.logits"] = torch.arange(32, dtype=torch.float32)
    tensors["mtp.fc.weight"] = torch.arange(128, dtype=torch.bfloat16).reshape(4, 32)
    SafeTensors.save(root / "model.safetensors", tensors)


def _check_generation(model, *, device):
    ids, media = _media()
    ids = ids.to(device)
    media = {name: value.to(device) for name, value in media.items()}
    model_dtype = model.dtype
    for name in ("pixel_values", "pixel_values_videos"):
        media[name] = media[name].to(model_dtype)
    full = model(ids, **media).logits
    first = {**media, "mm_token_type_ids": media["mm_token_type_ids"][:, :-2]}
    prefill = model(ids[:, :-2], **first, use_cache=True)
    state = prefill.cache
    assert set(state.kv) == {2, 4, 5}
    assert {visit for visit, channel in state.layers if channel == 0} == {0, 1, 3}
    assert {visit for visit, channel in state.convolution if channel == 0} == {0, 1, 3}
    assert not torch.equal(state.kv[2][0], state.kv[4][0])
    assert not torch.equal(state.get_recurrent_state(1), state.get_recurrent_state(3))
    cached = model(ids[:, -2:], cache=state, use_cache=True).logits
    tolerance = {"atol": 6e-6, "rtol": 5e-5} if model_dtype == torch.float32 else {"atol": 0.07, "rtol": 0.04}
    torch.testing.assert_close(cached, full[:, -2:], **tolerance)
    engine = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=4, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    assert engine.layer_count == 6
    alt = {**media, "pixel_values": -media["pixel_values"]}
    assert not torch.equal(full, model(ids, **alt).logits)
    prompts = list(ids[0].tolist())
    outputs = {i: [] for i in range(3)}
    engine.submit(0, prompts, max_new_tokens=3, processor_inputs=media)
    for request, token, _ in engine.step():
        outputs[request].append(token)
    engine.submit(1, prompts, max_new_tokens=3, processor_inputs=alt)
    engine.submit(2, prompts, max_new_tokens=3, processor_inputs=media)
    for _ in range(12):
        for request, token, _ in engine.step():
            outputs[request].append(token)
    for request, inputs in enumerate((media, alt, media)):
        candidate = ids
        expected = []
        for _ in range(3):
            kinds = (candidate == 60).long() + 2 * (candidate == 61).long()
            kinds[:, ids.size(1):] = 0
            prediction = model(candidate, **{**inputs, "mm_token_type_ids": kinds}).logits[:, -1].argmax(-1)
            expected.append(prediction.item())
            candidate = torch.cat((candidate, prediction[:, None]), dim=1)
        assert outputs[request] == expected
    # Text-only requests can reuse radix pages and their per-visit recurrent snapshots.
    def text_steps(request):
        return [token for _ in range(20) for ident, token, _ in engine.step() if ident == request]

    engine.submit(10, prompts, max_new_tokens=2)
    first_tokens = text_steps(10)
    page = engine._prefix.lookup(None, tuple(prompts[:4]))
    assert {visit for visit, _ in page.layers} == {2, 4, 5}
    assert {visit for _, visit, _ in page.sequence_state} == {0, 1, 3}
    engine.submit(11, prompts, max_new_tokens=2)
    engine._admit()
    assert engine._active[11].pages[0] is page and engine._active[11].position == 12
    assert len(first_tokens) == 2 and text_steps(11) == first_tokens
    return full.cpu()


@torch.inference_mode()
def test_sensenova_dense_oracle(oracle):
    from gptqmodel_torch.sensenova_loop import StandaloneSenseNovaLoop

    model = StandaloneSenseNovaLoop(oracle.config.to_dict())
    model.load_state_dict(oracle.state_dict(), strict=True)
    ids, media = _media()
    actual = _check_generation(model, device="cpu")
    expected = oracle(ids, use_cache=False, **media).logits
    torch.testing.assert_close(actual, expected, atol=9e-6, rtol=7e-5)


@torch.inference_mode()
def test_sensenova_calibrated_roundtrip(oracle, tmp_path):
    from gptqmodel_torch.checkpoint import checkpoint_tensors
    from tests.test_standalone_beam import unpack_weights

    source, packed, output = tmp_path / "source", tmp_path / "packed", tmp_path / "observed.safetensors"
    _write(source, oracle)
    subprocess.run([sys.executable, "-m", "tests.test_standalone_sensenova_loop", str(source), str(packed), str(output)],
                   cwd=Path(__file__).resolve().parents[1], check=True, timeout=180)
    saved = dict(checkpoint_tensors(packed))
    assert json.loads((packed / "quantize_config.json").read_text())["true_sequential"] is False
    for key in ("mtp.fc.weight", "model.language_model.loop_gate.logits", "model.language_model.layers.1.mhc_attn.bias"):
        expected = dict(checkpoint_tensors(source))[key]
        assert saved[key].dtype == expected.dtype and torch.equal(saved[key], expected)
    weights = unpack_weights(saved, "gptq_v2", 16, torch.float32)
    weights.pop("mtp.fc.weight")
    weights.pop("model.language_model.loop_gate.logits")
    assert set(weights) == set(oracle.state_dict())
    oracle.load_state_dict(weights, strict=True)
    ids, media = _media()
    expected = oracle(ids, use_cache=False, **media).logits
    actual = load_file(output)["logits"]
    torch.testing.assert_close(actual, expected, atol=9e-6, rtol=7e-5)


@torch.inference_mode()
def test_sensenova_publisher_awq_with_row_major_embedding(oracle, tmp_path):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.awq_quantize import quantize_awq_weight
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
    from gptqmodel_torch.checkpoint_inspection import inspect_checkpoint
    from tests.test_standalone_beam import unpack_weights

    source, packed = tmp_path / "source", tmp_path / "packed"
    _write(source, oracle)
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format="gemm")
    config = json.loads((packed / "config.json").read_text())
    config["architectures"] = ["Qwen3_5LoopForConditionalGeneration"]
    config["quantization_config"].update(
        lm_head=True, embedding={"bits": 4, "group_size": 16, "layout": "row_major", "zero_point": True},
    )
    tensors = dict(checkpoint_tensors(packed))
    root = "model.language_model.token_embedding."
    shape = tensors.pop(root + "weight").shape
    row, col = torch.arange(shape[0])[:, None], torch.arange(shape[1])[None, :]
    codes = (row * 3 + col * 7) % 16
    zeros = torch.cat((row % 7 + 4, (row + 3) % 7 + 4), -1)
    scales = (0.011 + torch.cat((row % 16, row % 11), -1) / 333).to(torch.float16)
    # Encode in natural nibble order with high bits in the two padded zero lanes.
    words = sum((codes[:, lane::8] << (4 * lane)) for lane in range(8)).to(torch.int32)
    zero_words = (zeros[:, :1] | (zeros[:, 1:] << 4) | 0x32195400).to(torch.int32)
    expected_embedding = (codes - zeros.repeat_interleave(16, dim=-1)) * scales.float().repeat_interleave(16, dim=-1)
    for key, value in quantize_awq_weight(tensors.pop("lm_head.weight"), group_size=16).items():
        tensors["lm_head." + key] = value
    unpacked = unpack_weights(tensors, "gemm", 16, torch.float32)
    dense = {key: value for key, value in unpacked.items() if key in oracle.state_dict()}
    dense[root + "weight"] = expected_embedding
    oracle.load_state_dict(dense)
    tensors.update({root + "qweight": words, root + "qzeros": zero_words, root + "scales": scales})
    (packed / "config.json").write_text(json.dumps(config))
    SafeTensors.save(packed / "model.safetensors", tensors)
    assert inspect_checkpoint(packed).packed_projections == 28
    model = load_checkpoint(packed, dtype=torch.float32)
    ids, media = _media()
    torch.testing.assert_close(model.get_input_embeddings()(ids), expected_embedding[ids], atol=0, rtol=0)
    expected = oracle(ids, use_cache=False, **media).logits
    torch.testing.assert_close(model(ids, **media).logits, expected, atol=9e-6, rtol=7e-5)
    bf16 = load_checkpoint(packed, dtype=torch.bfloat16)
    torch.testing.assert_close(bf16.get_input_embeddings()(ids), expected_embedding[ids].bfloat16(), atol=0, rtol=0)


@torch.inference_mode()
def _run(source, packed, output):
    _block_model_dependencies()
    from unittest.mock import patch

    from gptqmodel_torch import calibration, load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    ids, media = _media()
    rows = [{"input_ids": ids, **media}, {"input_ids": ids, **{**media, "pixel_values": -media["pixel_values"]}}]
    observed = set()
    collect = calibration._collect_stats

    def observe(layer, groups, hidden, run):
        stats = collect(layer, groups, hidden, run)
        index = layer.linear_attn.layer_idx if layer.linear else layer.self_attn.index
        expected = ids.size(1) * len(rows) * (2 if index in (1, 2) else 1)
        assert all(stat.tokens == expected for stat in stats)
        observed.add(index)
        return stats

    with patch.object(calibration, "_collect_stats", observe):
        quantize_checkpoint(source, packed, group_size=16, checkpoint_format="gptq_v2", calibration_data=rows)
    assert observed == {0, 1, 2, 3}
    bf16 = load_checkpoint(packed, dtype=torch.bfloat16)
    router = bf16.model.language_model.layers[1].mhc_attn
    assert router.bias.dtype == torch.float32 and router.bias[0].item() == 1 + 2**-12
    assert bf16.model.language_model.layers[1].input_layernorm.weight.dtype == torch.bfloat16
    model = load_checkpoint(packed, dtype=torch.float32)
    SafeTensors.save(output, {"logits": _check_generation(model, device="cpu")})


if __name__ == "__main__":
    _run(*map(Path, sys.argv[1:]))
