# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniMax-Text-01 packing and cached inference with both attention types."""

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig
from tests.test_minimax_m2_local_port import IDS, source_state, tiny_model
from tests.test_standalone_beam import unpack_weights
from tests.test_standalone_falcon_h1 import padding_probe


def fuse_experts(weights, layers, experts):
    for index in range(layers):
        prefix = f"model.layers.{index}.mlp.experts"
        gate_up, down = [], []
        for expert in range(experts):
            owner = f"{prefix}.{expert}"
            gate_up.append(torch.cat((weights.pop(f"{owner}.gate_proj.weight"), weights.pop(f"{owner}.up_proj.weight"))))
            down.append(weights.pop(f"{owner}.down_proj.weight"))
        weights[f"{prefix}.gate_up_proj"] = torch.stack(gate_up)
        weights[f"{prefix}.down_proj"] = torch.stack(down)
    return weights


@pytest.fixture(scope="module", params=("gemm", "gptq_v2"))
def minimax_checkpoint(request, tmp_path_factory):
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    kind = request.param
    calibrated = kind == "gptq_v2"
    source = tmp_path_factory.mktemp(f"minimax01-{kind}")
    oracle = tiny_model("minimax", shared=calibrated, postnorm=not calibrated)
    config = oracle.config.to_dict() | {"architectures": ["MiniMaxForCausalLM"]}
    (source / "config.json").write_text(json.dumps(config))
    physical = oracle.state_dict() if calibrated else source_state(oracle)
    save_file(physical, source / "model.safetensors")
    path = source / "packed"
    options = {"calibration_data": IDS.tolist(), "desc_act": True} if calibrated else {}
    quantize_checkpoint(source, path, group_size=16, checkpoint_format=kind, **options)
    weights = dict(checkpoint_tensors(path))
    assert sum(key.endswith(".qweight") for key in weights) == (31 if calibrated else 25)
    if calibrated:
        assert not torch.equal(weights["model.layers.0.self_attn.qkv_proj.g_idx"], torch.arange(32) // 16)
        for idx in range(2):
            key = f"model.layers.{idx}.coefficient.weight"
            torch.testing.assert_close(weights[key], physical[key], atol=0, rtol=0)
    dense = fuse_experts(unpack_weights(weights, kind, 16, torch.float32), 2, 3)
    oracle.load_state_dict(dense, strict=True)
    return path, oracle


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required",
))])
@torch.inference_mode()
def test_minimax01_mixed_attention_inference(minimax_checkpoint, device):
    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.dispatch import _BatchCache

    path, oracle = minimax_checkpoint
    oracle.to(device)
    model = load_checkpoint(path, device=device, dtype=torch.float32)
    assert [layer.lightning for layer in model.model.layers] == [True, False]
    ids = IDS.to(device)
    options = {"atol": 8e-5, "rtol": 8e-5}
    want = oracle(ids, use_cache=True)
    before = model(ids[:, :4], use_cache=True)
    after = model(ids[:, 4:6], cache=before.cache, use_cache=True)
    one = model(ids[:, 6:], cache=after.cache, use_cache=True)
    torch.testing.assert_close(torch.cat((before.logits, after.logits, one.logits), 1), want.logits, **options)
    torch.testing.assert_close(one.cache.get_recurrent_state(0), want.cache.get_linear_cache(0), **options)
    torch.testing.assert_close(one.cache.layers[1][0], want.cache.layers[1].keys, **options)
    torch.testing.assert_close(one.cache.layers[1][1], want.cache.layers[1].values, **options)
    assert one.cache.get_seq_length() == ids.size(1)

    padded = padding_probe(model, device, prefix=1)["padded"]
    want_padded = torch.cat([
        oracle(torch.tensor([row], device=device), use_cache=False).logits[0].cpu()
        for row in ([3, 11, 5], [3, 5, 6, 7, 8])
    ])
    torch.testing.assert_close(padded, want_padded, **options)

    dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
    prompt = IDS[0].tolist()
    dispatch.submit("warm", prompt[:-1], max_new_tokens=1)
    for _ in range(len(prompt) + 1):
        if dispatch.step():
            break
    assert dispatch._prefix
    samples = {"long": prompt, "short": [3, 8, 9]}
    expected, actual = {}, {name: [] for name in samples}
    for name, row in samples.items():
        dispatch.submit(name, row, max_new_tokens=3)
        sample = torch.tensor([row], device=device)
        expected[name] = []
        for _ in range(3):
            choice = oracle(sample, use_cache=False).logits[:, -1:].argmax(-1)
            expected[name].append(choice.item())
            sample = torch.cat((sample, choice), 1)
    for step in range(len(prompt) + 3):
        for name, token, done in dispatch.step():
            actual[name].append(token)
            assert done == (len(actual[name]) == 3)
        for name, request in dispatch._active.items():
            if not request.position:
                continue
            if step == 0 and name == "long":
                assert request.position == len(prompt)
            replay = model(torch.tensor([request.tokens[:request.position]], device=device), use_cache=True).cache
            page = _BatchCache([request], 2, len(model.model.layers))
            for got, reference in (
                (page.get_recurrent_state(0), replay.get_recurrent_state(0)),
                (page.layers[1].keys, replay.layers[1][0]), (page.layers[1].values, replay.layers[1][1]),
            ):
                torch.testing.assert_close(got, reference, **options)
    assert actual == expected


def test_released_minimax01_tensor_inventory():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    fixture = Path(__file__).parent / "fixtures/ports/minimax_m2/minimax_released_config.json"
    config = json.loads(fixture.read_text())
    config["quantization_config"] = {"quant_method": "awq", "bits": 4, "group_size": 128, "zero_point": True}
    with torch.device("meta"):
        model = decoder_class(config)(config)
    shapes, projections = _source_shapes(model)
    assert sum(layer.lightning for layer in model.model.layers) == 70
    assert len(shapes) == 8243 and len(projections) == 7930
    # Canonicalized physical shard headers from MiniMaxAI/MiniMax-Text-01-hf@f7ce0136.
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "557c38a8f8a1507c4269f5e2b57ed3b0c59222638275f17e873c86df62961525"


def test_known_minimax01_index_uses_physical_shard_membership(tmp_path, monkeypatch):
    from gptqmodel_torch import checkpoint

    index = tmp_path / "model.safetensors.index.json"
    first, second = "first.safetensors", "second.safetensors"
    weight_map = {"a": first, "b": second}
    index.write_text(json.dumps({"weight_map": weight_map}))
    save_file({"b": torch.ones(1)}, tmp_path / first)
    save_file({"a": torch.zeros(1)}, tmp_path / second)
    with pytest.raises(ValueError, match="shard contents do not match"):
        checkpoint._checkpoint_index(tmp_path, model_type="minimax")
    digest = hashlib.sha256(json.dumps(weight_map, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(checkpoint, "_MINIMAX_TEXT01_RELEASE_SHARD_MAP_SHA256", digest)
    with pytest.raises(ValueError, match="shard contents do not match"):
        checkpoint._checkpoint_index(tmp_path, model_type="mixtral")
    actual = checkpoint._checkpoint_index(tmp_path, model_type="minimax")
    assert Path(actual.refs["a"].path).name == second
    assert Path(actual.refs["b"].path).name == first

    save_file({"c": torch.zeros(1)}, tmp_path / second)
    with pytest.raises(ValueError, match="shard contents do not match"):
        checkpoint._checkpoint_index(tmp_path, model_type="minimax")


def test_release_embedding_copy_budget_is_only_for_the_embedding(tmp_path, monkeypatch):
    from datashoal.safetensors import TensorLimits

    from gptqmodel_torch import checkpoint, datashoal_limits

    monkeypatch.setattr(datashoal_limits, "model_weight_limits", lambda: TensorLimits(max_materialized_bytes=16))
    monkeypatch.setattr(checkpoint, "_MINIMAX_TEXT01_RELEASE_EMBEDDING_SHAPE", (4, 4))
    embedding = torch.arange(16, dtype=torch.float32).reshape(4, 4)
    tensors = {"model.embed_tokens.weight": embedding, "other": embedding + 1}
    save_file(tensors, tmp_path / "model.safetensors")
    index = checkpoint._checkpoint_index(tmp_path, model_type="minimax")
    assert index.limits.max_materialized_bytes == 16
    reader = index.load(granularity=lambda ref: ref.path, zero_copy=False)
    ref, found = next(reader)
    assert ref.name == "model.embed_tokens.weight" and found.equal(embedding)
    with pytest.raises(ValueError, match="max_materialized_bytes"):
        next(reader)
